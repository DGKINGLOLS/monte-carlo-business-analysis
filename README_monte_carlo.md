# Monte Carlo Business Risk Analysis App

A comprehensive Monte Carlo simulation tool for analyzing business acquisition risk and cashflow scenarios.

## Features

- **Business Acquisition Analysis**: Complete purchase price and financing structure modeling
- **Monte Carlo Simulation**: Risk analysis with thousands of scenario simulations
- **Interactive Visualizations**: Plotly charts with simulation path tracking
- **Cash Reserve Modeling**: Realistic bankruptcy simulation with configurable buffers
- **Multiple Time Frequencies**: Daily, monthly, or yearly analysis
- **BBQ Restaurant Optimization**: Demand forecasting and profit optimization

## Live Demo

🚀 **[Try the app live on Streamlit Cloud](https://your-app-url.streamlit.app)**

## Local Installation

```bash
pip install -r requirements.txt
streamlit run monte_carlo_app.py
```

## Usage

1. Select **Business Cashflow** mode for acquisition analysis
2. Enter historical cashflow data (comma-separated)
3. Set purchase price and down payment percentage
4. Configure simulation parameters
5. Run Monte Carlo analysis with visualization options

## Key Parameters

- **Purchase Price**: Total business acquisition cost
- **Down Payment**: Percentage of cash investment
- **Interest Rate**: Annual financing rate
- **Cash Reserve**: Buffer in months of debt payments
- **Simulation Period**: Time horizon for analysis
- **Monte Carlo Runs**: Number of scenarios (recommended: 10,000+)

## Deployment

This app is designed for **Streamlit Cloud Community** deployment:

1. Push to GitHub repository
2. Connect to Streamlit Cloud
3. Deploy with `monte_carlo_app.py` as main file
4. Dependencies auto-installed from `requirements.txt`

## Technical Requirements

- Python 3.7+
- Streamlit 1.28+
- NumPy, Pandas, Matplotlib, Plotly, scikit-learn
- Optional: Excel file upload support

## License

MIT License - see LICENSE file for details