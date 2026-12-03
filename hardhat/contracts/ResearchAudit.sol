// SPDX-License-Identifier: UNLICENSED
pragma solidity ^0.8.39;

contract ResearchAudit {
    struct AuditRecord {
        bytes32 recordHash;
        address submitter;
        uint64 timestamp;
        string asset;
        string runId;
    }

    address public owner;
    mapping(address => bool) public authorizedSubmitters;

    mapping(bytes32 => AuditRecord) private _records;
    mapping(bytes32 => bool) private _exists;
    bytes32[] private _recordHashes;

    event AuditAnchored(
        bytes32 indexed recordHash,
        address indexed submitter,
        uint64 timestamp,
        string asset,
        string runId
    );
    event SubmitterAuthorizationUpdated(address indexed account, bool allowed);
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);

    error NotOwner();
    error NotAuthorizedSubmitter();
    error ZeroAddress();
    error ZeroRecordHash();
    error DuplicateRecordHash(bytes32 recordHash);
    error IndexOutOfBounds(uint256 index, uint256 length);

    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    modifier onlyAuthorized() {
        if (msg.sender != owner && !authorizedSubmitters[msg.sender]) {
            revert NotAuthorizedSubmitter();
        }
        _;
    }

    constructor(address initialSubmitter) {
        owner = msg.sender;
        emit OwnershipTransferred(address(0), msg.sender);

        if (initialSubmitter != address(0)) {
            authorizedSubmitters[initialSubmitter] = true;
            emit SubmitterAuthorizationUpdated(initialSubmitter, true);
        }
    }

    function transferOwnership(address newOwner) external onlyOwner {
        if (newOwner == address(0)) revert ZeroAddress();
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }

    function setAuthorizedSubmitter(address account, bool allowed) external onlyOwner {
        if (account == address(0)) revert ZeroAddress();
        authorizedSubmitters[account] = allowed;
        emit SubmitterAuthorizationUpdated(account, allowed);
    }

    function anchor(
        bytes32 recordHash,
        string calldata asset,
        string calldata runId
    ) external onlyAuthorized {
        if (recordHash == bytes32(0)) revert ZeroRecordHash();
        if (_exists[recordHash]) revert DuplicateRecordHash(recordHash);

        uint64 ts = uint64(block.timestamp);
        _exists[recordHash] = true;
        _recordHashes.push(recordHash);
        _records[recordHash] = AuditRecord({
            recordHash: recordHash,
            submitter: msg.sender,
            timestamp: ts,
            asset: asset,
            runId: runId
        });

        emit AuditAnchored(recordHash, msg.sender, ts, asset, runId);
    }

    function anchorBatch(
        bytes32[] calldata recordHashes, 
        string[] calldata assets, 
        string[] calldata runIds
    ) external onlyAuthorized{
        require(
            recordHashes.length == assets.length && assets.length == runIds.length,
            "Array lengths must be the same."
        );

        for (uint i = 0; i < recordHashes.length; i++){
            uint64 ts = uint64(block.timestamp);
            if (recordHashes[i] == bytes32(0) || _exists[recordHashes[i]]) {
                continue; //skip invalid entries
            }

            _exists[recordHashes[i]] = true;
            _recordHashes.push(recordHashes[i]);
            _records[recordHashes[i]] = AuditRecord({
                recordHash: recordHashes[i],
                submitter: msg.sender,
                timestamp: ts,
                asset: assets[i],
                runId: runIds[i]
            });

            emit AuditAnchored(recordHashes[i], msg.sender, ts, assets[i], runIds[i]);
        }
    }

    function getRecord(bytes32 recordHash) external view returns (AuditRecord memory) {
        return _records[recordHash];
    }

    function isAnchored(bytes32 recordHash) external view returns (bool) {
        return _exists[recordHash];
    }

    function totalAnchored() external view returns (uint256) {
        return _recordHashes.length;
    }

    function getRecordHashAt(uint256 index) external view returns (bytes32) {
        if (index >= _recordHashes.length) {
            revert IndexOutOfBounds(index, _recordHashes.length);
        }
        return _recordHashes[index];
    }
}