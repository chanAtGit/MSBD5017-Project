## How to test Smart Contract
The smart contract is already deployed on the Chainlab testnet on the address 0x2321e8745f1f5b380EB884e0A763Cf137d31b043. However for testing, it is more convenient to do so on a local EVM node.

First, make sure you have the right packages installed on python.
```bash
python requirements.txt
```

Make sure you are at the hardhat directory.
```bash
cd hardhat
```

Start a local EVM node.
```bash
npx hardhat node
```

Next, open a new terminal, navigate to the hardhat directory, and deploy a ResearchAudit smart contract on the node.
```bash
npx hardhat ignition deploy ignition/modules/ResearchAudit.ts --network localhost
```

Finally, run the test audit.
```bash
pytest testAudit.py
```
You should see that it passed all six tests.