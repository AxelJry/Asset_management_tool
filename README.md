# DeVinci Fund Management — Quant Dashboard

Live demo:
http://devinci-quant-dashboard-env.eba-kr9rbe9x.eu-north-1.elasticbeanstalk.com/

Project overview
----------------
DeVinci Fund Management – Quant Dashboard is a Streamlit web application for
financial market analysis, single asset strategies and portfolio construction.

Modules
-------
- Market Overview: snapshot of major assets, winners and losers.
- Single Asset (Quant A): price, volatility, Sharpe ratio, max drawdown.
- Portfolio Strategy (Quant B): multi-asset portfolio with custom weights,
  rebalancing, capital input, risk contribution and performance metrics.

Run locally
-----------
1. Clone the repository
   git clone git@github.com:Skrynox/Asset_management_tool.git
   cd Asset_management_tool

2. Install dependencies
   pip install -r requirements.txt

3. Run the app
   streamlit run app.py

Deployment on AWS Elastic Beanstalk
-----------------------------------
Start command used by Elastic Beanstalk:

web: streamlit run app.py --server.port=8000 --server.address=0.0.0.0 --server.headless=true

To deploy:
git archive -o deploy.zip HEAD
Upload deploy.zip using "Upload and Deploy" in Elastic Beanstalk.

Tech stack
----------
Python, Streamlit, pandas, numpy, plotly, yfinance, AWS Elastic Beanstalk.

Author
------
Axel Jarry & David Gabai – ESILV Financial Engineering (M1)
