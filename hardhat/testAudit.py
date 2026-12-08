import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest
from web3 import Web3
from web3.exceptions import ContractCustomError, ContractLogicError

REVERT_ERRORS = (ContractLogicError, ContractCustomError)


def unique_sha256_bytes32(prefix: str) -> bytes:
    return hashlib.sha256(f"{prefix}-{uuid.uuid4()}".encode("utf-8")).digest()


def send_tx(w3: Web3, fn_call, private_key: str, sender: str):
    tx = fn_call.build_transaction(
        {
            "from": sender,
            "nonce": w3.eth.get_transaction_count(sender),
            "chainId": w3.eth.chain_id,
            "gasPrice": w3.eth.gas_price,
        }
    )
    signed = w3.eth.account.sign_transaction(tx, private_key=private_key)
    raw_tx = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
    tx_hash = w3.eth.send_raw_transaction(raw_tx)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    assert receipt["status"] == 1, f"Transaction failed: {tx_hash.hex()}"
    return receipt


@pytest.fixture(scope="session")
def contract_abi():
    abi_path = os.getenv("AUDIT_CONTRACT_ABI_PATH", "artifacts/contracts/ResearchAudit.sol/ResearchAudit.json")
    assert abi_path, (
        "Set AUDIT_CONTRACT_ABI_PATH to the Hardhat artifact JSON path "
        "(e.g., artifacts/contracts/ResearchAudit.sol/ResearchAudit.json)."
    )
    artifact_file = Path(abi_path)
    assert artifact_file.is_file(), f"ABI artifact file not found: {artifact_file}"

    data = json.loads(artifact_file.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "abi" in data:
        return data["abi"]
    if isinstance(data, list):
        return data

    raise ValueError(f"Unrecognized ABI format in {artifact_file}")


@pytest.fixture(scope="session")
def w3():
    rpc_url = os.getenv("TEST_RPC_URL", "http://127.0.0.1:8545")
    client = Web3(Web3.HTTPProvider(rpc_url))
    assert client.is_connected(), f"Could not connect to RPC at {rpc_url}"
    return client


@pytest.fixture(scope="session")
def accounts(w3):
    # Default Anvil / Hardhat test keys (never use in production)
    owner_key = os.getenv(
        "OWNER_PRIVATE_KEY",
        "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
    )
    agent_key = os.getenv(
        "AGENT_PRIVATE_KEY",
        "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d",
    )
    outsider_key = os.getenv(
        "OUTSIDER_PRIVATE_KEY",
        "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a",
    )

    owner_acc = w3.eth.account.from_key(owner_key)
    agent_acc = w3.eth.account.from_key(agent_key)
    outsider_acc = w3.eth.account.from_key(outsider_key)
    return {
        "owner": (owner_acc.address, owner_key),
        "agent": (agent_acc.address, agent_key),
        "outsider": (outsider_acc.address, outsider_key),
    }


@pytest.fixture(scope="session")
def audit_contract(w3, contract_abi):
    contract_address = os.getenv("AUDIT_CONTRACT_ADDRESS", "0x5FbDB2315678afecb367f032d93F642f64180aa3")
    assert contract_address, (
        "Set AUDIT_CONTRACT_ADDRESS to the address of the already-deployed ResearchAudit contract."
    )
    checksum_address = Web3.to_checksum_address(contract_address)
    code = w3.eth.get_code(checksum_address)
    assert len(code) > 0, f"No contract bytecode found at {checksum_address}"
    return w3.eth.contract(address=checksum_address, abi=contract_abi)

@pytest.fixture(scope="session", autouse=True)
def ensure_agent_authorized(w3, audit_contract, accounts):
    owner_addr, owner_key = accounts["owner"]
    agent_addr, _ = accounts["agent"]
    if not audit_contract.functions.authorizedSubmitters(agent_addr).call():
        send_tx(
            w3,
            audit_contract.functions.setAuthorizedSubmitter(agent_addr, True),
            private_key=owner_key,
            sender=owner_addr,
        )


def test_deployed_contract_state_and_permissions(audit_contract, accounts):
    owner_addr, _ = accounts["owner"]
    agent_addr, _ = accounts["agent"]
    outsider_addr, _ = accounts["outsider"]

    assert audit_contract.functions.owner().call() == owner_addr
    assert audit_contract.functions.authorizedSubmitters(agent_addr).call() is True
    assert audit_contract.functions.authorizedSubmitters(outsider_addr).call() is False
    assert isinstance(audit_contract.functions.totalAnchored().call(), int)


def test_anchor_by_authorized_agent_and_event(w3, audit_contract, accounts):
    agent_addr, agent_key = accounts["agent"]
    digest = unique_sha256_bytes32("audit-record")
    before_total = audit_contract.functions.totalAnchored().call()

    receipt = send_tx(
        w3,
        audit_contract.functions.anchor(digest, "ETH-USD", "run-001"),
        private_key=agent_key,
        sender=agent_addr,
    )

    after_total = audit_contract.functions.totalAnchored().call()
    assert audit_contract.functions.isAnchored(digest).call() is True
    assert after_total == before_total + 1
    assert audit_contract.functions.getRecordHashAt(after_total - 1).call() == digest

    record = audit_contract.functions.getRecord(digest).call()
    assert record[0] == digest
    assert record[1] == agent_addr
    assert record[2] > 0
    assert record[3] == "ETH-USD"
    assert record[4] == "run-001"

    events = audit_contract.events.AuditAnchored().process_receipt(receipt)
    assert len(events) == 1
    assert events[0]["args"]["recordHash"] == digest
    assert events[0]["args"]["submitter"] == agent_addr
    assert events[0]["args"]["asset"] == "ETH-USD"
    assert events[0]["args"]["runId"] == "run-001"


def test_anchor_rejects_unauthorized_zero_hash_and_duplicates(w3, audit_contract, accounts):
    agent_addr, agent_key = accounts["agent"]
    outsider_addr, outsider_key = accounts["outsider"]
    digest = unique_sha256_bytes32("audit-record-dup")

    with pytest.raises(REVERT_ERRORS):
        send_tx(
            w3,
            audit_contract.functions.anchor(digest, "BTC-USD", "run-unauth"),
            private_key=outsider_key,
            sender=outsider_addr,
        )

    with pytest.raises(REVERT_ERRORS):
        send_tx(
            w3,
            audit_contract.functions.anchor(b"\x00" * 32, "BTC-USD", "run-zero"),
            private_key=agent_key,
            sender=agent_addr,
        )

    send_tx(
        w3,
        audit_contract.functions.anchor(digest, "BTC-USD", "run-first"),
        private_key=agent_key,
        sender=agent_addr,
    )

    with pytest.raises(REVERT_ERRORS):
        send_tx(
            w3,
            audit_contract.functions.anchor(digest, "BTC-USD", "run-second"),
            private_key=agent_key,
            sender=agent_addr,
        )


def test_anchor_batch_skips_zero_and_duplicates(w3, audit_contract, accounts):
    agent_addr, agent_key = accounts["agent"]
    h1 = unique_sha256_bytes32("batch-1")
    h2 = unique_sha256_bytes32("batch-2")
    before_total = audit_contract.functions.totalAnchored().call()

    send_tx(
        w3,
        audit_contract.functions.anchor(h1, "SOL-USD", "run-initial"),
        private_key=agent_key,
        sender=agent_addr,
    )

    receipt = send_tx(
        w3,
        audit_contract.functions.anchorBatch(
            [h1, b"\x00" * 32, h2],
            ["SOL-USD", "BAD-HASH", "AVAX-USD"],
            ["run-dup", "run-zero", "run-new"],
        ),
        private_key=agent_key,
        sender=agent_addr,
    )

    assert audit_contract.functions.isAnchored(h2).call() is True
    assert audit_contract.functions.totalAnchored().call() == before_total + 2

    events = audit_contract.events.AuditAnchored().process_receipt(receipt)
    assert len(events) == 1
    assert events[0]["args"]["recordHash"] == h2
    assert events[0]["args"]["runId"] == "run-new"


def test_get_record_hash_at_out_of_bounds(audit_contract):
    total = audit_contract.functions.totalAnchored().call()
    with pytest.raises(REVERT_ERRORS):
        audit_contract.functions.getRecordHashAt(total).call()


def test_submitter_allowlist_and_ownership_transfer(w3, audit_contract, accounts):
    owner_addr, owner_key = accounts["owner"]
    outsider_addr, outsider_key = accounts["outsider"]
    new_owner_addr, _ = accounts["agent"]
    digest = unique_sha256_bytes32("audit-after-grant")

    with pytest.raises(REVERT_ERRORS):
        send_tx(
            w3,
            audit_contract.functions.setAuthorizedSubmitter(outsider_addr, True),
            private_key=outsider_key,
            sender=outsider_addr,
        )

    send_tx(
        w3,
        audit_contract.functions.setAuthorizedSubmitter(outsider_addr, True),
        private_key=owner_key,
        sender=owner_addr,
    )
    assert audit_contract.functions.authorizedSubmitters(outsider_addr).call() is True

    send_tx(
        w3,
        audit_contract.functions.anchor(digest, "LINK-USD", "run-granted"),
        private_key=outsider_key,
        sender=outsider_addr,
    )
    assert audit_contract.functions.isAnchored(digest).call() is True

    send_tx(
        w3,
        audit_contract.functions.transferOwnership(new_owner_addr),
        private_key=owner_key,
        sender=owner_addr,
    )
    assert audit_contract.functions.owner().call() == new_owner_addr