# CoinGecko API key setup

1. Open the `.env` file in this project root.
2. Paste your **new** CoinGecko Demo API key after the equals sign:

   ```env
   COINGECKO_API_KEY=YOUR_NEW_DEMO_API_KEY
   ```

3. Save the file. Do not add quotation marks.
4. Install project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

The data-collection modules load this root `.env` automatically using `python-dotenv`.

## Security

- Never paste the API key into Python source code.
- Never commit `.env` to Git. The project `.gitignore` excludes it.
- The API key shown in the earlier screenshot should be revoked. Paste only the replacement key here.
- Do not share the completed `.env` file or upload it to GitHub.

## Current integration limitation

This configures the API key for the CoinGecko SDK. It does not yet make the current 14-day hourly data pipeline compatible with the Quant module's long daily-history requirement, nor does it complete the Agent's live CoinGecko adapter. That integration is a separate development step.
