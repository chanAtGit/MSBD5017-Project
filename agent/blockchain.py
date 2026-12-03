from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict


AUDIT_ABI = [
    {
        "inputs": [
            {"internalType": "bytes32", "name": "recordHash", "type": "bytes32"},
            {"internalType": "string", "name": "asset", "type": "string"},
            {"internalType": "string", "name": "runId", "type": "string"},
        ],
        "name": "anchor",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "anonymous": False,
        "inputs": [
            {"indexed": True, "internalType": "bytes32", "name": "recordHash", "type": "bytes32"},
            {"indexed": False, "internalType": "string", "name": "asset", "type": "string"},
            {"indexed": False, "internalType": "string", "name": "runId", "type": "string"},
            {"indexed": True, "internalType": "address", "name": "submitter", "type": "address"},
            {"indexed": False, "internalType": "uint256", "name": "timestamp", "type": "uint256"},
        ],
        "name": "ResearchAnchored",
        "type": "event",
    },
]


@dataclass
class Web3ContractSubmitter:
    """Submit an audit hash to a deployed ResearchAudit contract.

    Importing web3 is lazy so baseline/offline runs do not need blockchain packages.
    The private key is read from the caller/environment and is never logged or stored.
    """

    rpc_url: str
    private_key: str
    contract_address: str
    chain_id: int | None = None
    receipt_timeout: int = 120

    @classmethod
    def from_env(cls) -> "Web3ContractSubmitter":
        rpc = os.getenv("EVM_RPC_URL", "").strip()
        key = os.getenv("EVM_PRIVATE_KEY", "").strip()
        address = os.getenv("AUDIT_CONTRACT_ADDRESS", "").strip()
        if not rpc or not key or not address:
            raise RuntimeError(
                "Blockchain submission requires EVM_RPC_URL, EVM_PRIVATE_KEY and AUDIT_CONTRACT_ADDRESS"
            )
        chain_raw = os.getenv("EVM_CHAIN_ID", "").strip()
        return cls(rpc, key, address, int(chain_raw) if chain_raw else None)

    def submit(self, record_hash: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        try:
            from web3 import Web3
        except ImportError as exc:
            raise RuntimeError("web3 is not installed; install project requirements first") from exc

        digest = record_hash[2:] if record_hash.startswith("0x") else record_hash
        if len(digest) != 64:
            raise ValueError("record_hash must be a 32-byte SHA-256 hex digest")
        try:
            digest_bytes = bytes.fromhex(digest)
        except ValueError as exc:
            raise ValueError("record_hash is not valid hex") from exc

        w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 30}))
        if not w3.is_connected():
            raise RuntimeError("Could not connect to EVM RPC")

        account = w3.eth.account.from_key(self.private_key)
        contract = w3.eth.contract(address=Web3.to_checksum_address(self.contract_address), abi=AUDIT_ABI)
        asset = str(metadata.get("asset") or "")
        run_id = str(metadata.get("run_id") or "")
        chain_id = self.chain_id or int(w3.eth.chain_id)
        nonce = w3.eth.get_transaction_count(account.address)

        fn = contract.functions.anchor(digest_bytes, asset, run_id)
        tx_base = {
            "from": account.address,
            "nonce": nonce,
            "chainId": chain_id,
        }
        latest = w3.eth.get_block("latest")
        base_fee = latest.get("baseFeePerGas")
        if base_fee is not None:
            priority = int(w3.to_wei(1, "gwei"))
            tx_base["maxPriorityFeePerGas"] = priority
            tx_base["maxFeePerGas"] = int(base_fee) * 2 + priority
        else:
            tx_base["gasPrice"] = int(w3.eth.gas_price)

        gas_estimate = int(fn.estimate_gas(tx_base))
        tx_base["gas"] = max(int(gas_estimate * 1.2), gas_estimate + 10_000)
        tx = fn.build_transaction(tx_base)
        signed = w3.eth.account.sign_transaction(tx, private_key=self.private_key)
        raw_tx = getattr(signed, "raw_transaction", None)
        if raw_tx is None:  # web3.py 6.x compatibility
            raw_tx = getattr(signed, "rawTransaction")
        tx_hash = w3.eth.send_raw_transaction(raw_tx)
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=self.receipt_timeout)
        ok = int(receipt.get("status", 0)) == 1
        return {
            "status": "submitted" if ok else "reverted",
            "submitted": bool(ok),
            "record_hash": record_hash,
            "tx_hash": w3.to_hex(tx_hash),
            "block_number": int(receipt.get("blockNumber")) if receipt.get("blockNumber") is not None else None,
            "chain_id": chain_id,
            "contract_address": Web3.to_checksum_address(self.contract_address),
            "reason": None if ok else "transaction receipt status != 1",
        }
