import streamlit as st
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split



# --- UI: Mode Selection ---
mode = st.selectbox(
    "Select Prediction Mode",
    ["Business Cashflow", "Texas BBQ Restaurant Demand"]
)

if mode == "Texas BBQ Restaurant Demand":
    uploaded_file = st.file_uploader("Upload Excel file with historical data (optional)", type=["xlsx", "xls"], key="bbq_excel")
elif mode == "Business Cashflow":
    uploaded_file = st.file_uploader("Upload Excel file with historical data (optional)", type=["xlsx", "xls"], key="business_excel")
else:
    uploaded_file = None
excel_data = None
excel_col = None
if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    st.write("Preview of uploaded data:")
    st.write(df)
    excel_col = st.selectbox("Select column for simulation data:", df.columns)
    excel_data = df[excel_col].dropna().values



# --- User Inputs ---
if mode == "Business Cashflow":
    # Cashflow frequency selection
    cashflow_frequency = st.selectbox(
        "Cashflow frequency:",
        ["Daily", "Monthly", "Yearly"],
        index=2  # Default to Yearly
    )
    
    # Adjust input labels and defaults based on frequency
    if cashflow_frequency == "Daily":
        freq_label = "daily"
        default_cashflows = "300, 350, 280, 400, 380, 320, 450"
        freq_multiplier = 365
        period_label = "days"
    elif cashflow_frequency == "Monthly": 
        freq_label = "monthly"
        default_cashflows = "10000, 11000, 9500, 12500, 11500, 10800, 13000"
        freq_multiplier = 12
        period_label = "months"
    else:  # Yearly
        freq_label = "annual"
        default_cashflows = "120000, 130000, 110000, 150000, 140000, 135000"
        freq_multiplier = 1
        period_label = "years"
    
    if excel_data is not None:
        historical_cashflows = np.array(excel_data)
        cashflow_str = None
        st.info(f"Using uploaded data as {freq_label} cashflow values")
    else:
        cashflow_str = st.text_input(
            f"Historical {freq_label} cashflows (comma-separated):",
            value=default_cashflows
        )
        historical_cashflows = np.array([float(x.strip()) for x in cashflow_str.split(",") if x.strip()])
    
    # Simulation period inputs
    if cashflow_frequency == "Daily":
        simulation_period = st.number_input("Days to simulate:", min_value=30, max_value=3650, value=365, step=30)
        years = simulation_period / 365  # Convert to years for calculations
    elif cashflow_frequency == "Monthly":
        simulation_period = st.number_input("Months to simulate:", min_value=6, max_value=360, value=60, step=6)
        years = simulation_period / 12  # Convert to years for calculations
    else:  # Yearly
        simulation_period = st.number_input("Years to simulate:", min_value=1, max_value=30, value=5, step=1)
        years = simulation_period
    
    simulations = st.number_input("Number of Monte Carlo simulations:", min_value=100, max_value=50000, value=10000, step=100)
    interest_rate = st.number_input("Annual interest rate (%)", min_value=0.01, max_value=1.0, value=0.08, step=0.01)
    amortization_years = st.number_input("Debt amortization period (years):", min_value=1, max_value=30, value=5, step=1)
    
    # Business purchase structure
    st.markdown("**Business Purchase & Financing:**")
    col1, col2 = st.columns(2)
    
    with col1:
        purchase_price = st.number_input(
            "Business purchase price ($):", 
            min_value=10000, 
            value=500000, 
            step=10000,
            help="Total price to acquire the business"
        )
    
    with col2:
        down_payment_pct = st.number_input(
            "Down payment (%):",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            step=5.0,
            help="Percentage of purchase price paid as down payment"
        )
    
    # Calculate debt amount from purchase price and down payment
    down_payment_amount = purchase_price * (down_payment_pct / 100)
    calculated_debt = purchase_price - down_payment_amount
    
    # Option to use custom debt amount
    use_custom_debt = st.checkbox("Use custom debt amount", help="Override calculated debt with custom amount")
    
    if use_custom_debt:
        debt_amount = st.number_input(
            "Custom debt amount ($):",
            min_value=0,
            value=int(calculated_debt),
            step=1000,
            help="Enter custom debt amount (overrides purchase price calculation)"
        )
    else:
        debt_amount = calculated_debt
    
    # Show complete financing breakdown
    if debt_amount > 0:
        # Calculate payment preview
        annual_payment_preview = debt_amount * interest_rate / (1 - (1 + interest_rate) ** -amortization_years)
        
        # Display financing summary
        st.markdown("**💰 Financing Summary:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Purchase Price", f"${purchase_price:,.0f}")
            st.metric("Down Payment", f"${down_payment_amount:,.0f}", f"{down_payment_pct}%")
        
        with col2:
            st.metric("Debt Amount", f"${debt_amount:,.0f}")
            st.metric("Loan-to-Value", f"{(debt_amount/purchase_price)*100:.1f}%")
        
        with col3:
            st.metric("Annual Payment", f"${annual_payment_preview:,.0f}")
            st.metric("Monthly Payment", f"${annual_payment_preview/12:,.0f}")
    
    # Cash reserve buffer
    st.markdown("**Cash Reserve Buffer:**")
    initial_reserve_months = st.number_input(
        "Initial cash reserve (months of debt payments):",
        min_value=0.0, max_value=24.0, value=6.0, step=0.5,
        help="Cash buffer to handle temporary shortfalls. Higher reserves reduce distress probability."
    )


# --- Parse Data ---
if mode == "Texas BBQ Restaurant Demand":
    pass  # No longer checking length here, handled in fallback section
elif mode == "Business Cashflow":
    if len(historical_cashflows) < 2:
        st.error("Please provide at least two years of cashflow data.")
        st.stop()

# --- Compute log returns for simulation (original model) ---
if mode == "Business Cashflow" and 'historical_cashflows' in locals():
    log_returns = np.diff(np.log(historical_cashflows))
    mu = np.mean(log_returns)
    sigma = np.std(log_returns)


# --- Markov Chain Model Setup ---
from sklearn.cluster import KMeans

def discretize_series(series, n_states=3):
    """Discretize a 1D series into n_states using k-means clustering."""
    arr = series.reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_states, n_init=10, random_state=42)
    states = kmeans.fit_predict(arr)
    state_values = [series[states == i].mean() for i in range(n_states)]
    order = np.argsort(state_values)
    state_map = {old: new for new, old in enumerate(order)}
    states = np.array([state_map[s] for s in states])
    state_values = np.array([state_values[i] for i in order])
    return states, state_values

def build_transition_matrix(states, n_states):
    matrix = np.zeros((n_states, n_states))
    for (i, j) in zip(states[:-1], states[1:]):
        matrix[i, j] += 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums!=0)
    return matrix

def simulate_markov_distress(debt_amount, n_sim=10000, n_states=3, start_mode="Last observed", store_paths=False, max_paths_to_store=None, initial_reserve_months=6):
    """Simulate distress using a Markov chain with cash reserve buffer.

    start_mode options:
      - "Last observed": start every simulation from the last historical state
      - "Random (uniform)": start from a random state chosen uniformly each sim
      - "Random (weighted by frequency)": start from a state sampled according to empirical state frequencies
    """
    states, state_values = discretize_series(historical_cashflows, n_states)
    transition_matrix = build_transition_matrix(states, n_states)
    
    # Use direct debt amount provided by user
    debt = debt_amount
    annual_payment = annual_debt_payment(debt, interest_rate, amortization_years)
    payment = convert_to_period_payment(annual_payment, cashflow_frequency)
    
    # Calculate initial reserve (months of payments converted to periods)
    if cashflow_frequency == "Daily":
        reserve_periods = initial_reserve_months * 30  # Approximate days per month
    elif cashflow_frequency == "Monthly":
        reserve_periods = initial_reserve_months
    else:  # Yearly
        reserve_periods = initial_reserve_months / 12
    
    initial_reserve = payment * reserve_periods
    distress_count = 0
    
    # Store simulation paths if requested
    simulation_paths = [] if store_paths else None
    max_sims_to_store = max_paths_to_store if max_paths_to_store is not None else int(n_sim)  # Store all simulations by default

    # Precompute empirical frequencies for weighted sampling
    unique, counts = np.unique(states, return_counts=True)
    freq = np.zeros(n_states)
    freq[unique] = counts / counts.sum()

    for sim_idx in range(int(n_sim)):
        # choose starting state according to start_mode
        if start_mode == "Last observed":
            state = states[-1]
        elif start_mode == "Random (uniform)":
            state = np.random.choice(np.arange(n_states))
        elif start_mode == "Random (weighted by frequency)":
            # fallback to uniform if freq sums to zero
            if freq.sum() == 0:
                state = np.random.choice(np.arange(n_states))
            else:
                state = np.random.choice(np.arange(n_states), p=freq)
        else:
            # unknown mode: default to last observed
            state = states[-1]

        # Initialize cash reserve for this simulation
        cash_reserve = initial_reserve
        
        # Store path for first few simulations (now tracking cash reserve)
        if store_paths and sim_idx < max_sims_to_store:
            reserve_path = [cash_reserve]
        
        distressed = False
        for period in range(int(simulation_period)):
            cashflow = state_values[state]
            net_cashflow = cashflow - payment
            
            # Update cash reserve
            cash_reserve += net_cashflow
            
            # Check for distress (negative cash reserve)
            if cash_reserve < 0:
                distress_count += 1
                distressed = True
                if store_paths and sim_idx < max_sims_to_store:
                    reserve_path.append(cash_reserve)  # Record the negative balance
                break
            
            # Store cash reserve for this period
            if store_paths and sim_idx < max_sims_to_store:
                reserve_path.append(cash_reserve)
            
            # Transition to next state
            probs = transition_matrix[state]
            if probs.sum() == 0:
                next_state = state
            else:
                next_state = np.random.choice(np.arange(n_states), p=probs)
            state = next_state
        
        # Store the complete path for this simulation
        if store_paths and sim_idx < max_sims_to_store:
            simulation_paths.append({
                'path': reserve_path,
                'distressed': distressed,
                'simulation': sim_idx + 1
            })
    
    distress_prob = distress_count / n_sim
    if store_paths:
        return distress_prob, payment, simulation_paths
    return distress_prob, payment

def annual_debt_payment(debt, rate, years):
    """Calculate annual payment for amortizing debt."""
    return debt * rate / (1 - (1 + rate) ** -years)

def convert_to_period_payment(annual_payment, frequency):
    """Convert annual payment to the specified frequency."""
    if frequency == "Daily":
        return annual_payment / 365
    elif frequency == "Monthly":
        return annual_payment / 12
    else:  # Yearly
        return annual_payment

def convert_to_annual_cashflow(cashflows, frequency):
    """Convert cashflow data to annual equivalent for leverage calculation."""
    if frequency == "Daily":
        return np.array(cashflows) * 365
    elif frequency == "Monthly":
        return np.array(cashflows) * 12
    else:  # Yearly
        return np.array(cashflows)

def plot_simulation_paths(simulation_paths, payment, title="Monte Carlo Simulation Paths", show_distressed=True, show_successful=True):
    """Create a visualization of individual simulation paths."""
    
    # Create figure with matplotlib for Streamlit
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Separate distressed and non-distressed simulations for better plotting control
    distressed_sims = [sim for sim in simulation_paths if sim['distressed']]
    non_distressed_sims = [sim for sim in simulation_paths if not sim['distressed']]
    
    # Plot non-distressed simulations first (in background) if enabled
    if show_successful:
        for sim_data in non_distressed_sims:
            path = sim_data['path']
            periods_range = list(range(len(path)))
            ax.plot(periods_range, path, color='green', alpha=0.2, linewidth=0.8)
    
    # Plot distressed simulations on top (more visible) if enabled
    if show_distressed:
        for sim_data in distressed_sims:
            path = sim_data['path']
            periods_range = list(range(len(path)))
            ax.plot(periods_range, path, color='red', alpha=0.7, linewidth=1.2)
    
    # Add legend entries manually based on what's being shown
    if show_successful and non_distressed_sims:
        ax.plot([], [], color='green', alpha=0.7, linewidth=2, label=f'Solvent ({len(non_distressed_sims)})')
    if show_distressed and distressed_sims:
        ax.plot([], [], color='red', alpha=0.7, linewidth=2, label=f'Bankrupt ({len(distressed_sims)})')
    
    # Determine labels based on frequency
    if 'cashflow_frequency' in globals():
        if cashflow_frequency == "Daily":
            xlabel = 'Days'
            ylabel = 'Cash Reserve ($)'
        elif cashflow_frequency == "Monthly":
            xlabel = 'Months' 
            ylabel = 'Cash Reserve ($)'
        else:
            xlabel = 'Years'
            ylabel = 'Cash Reserve ($)'
    else:
        xlabel = 'Time Periods'
        ylabel = 'Cash Reserve ($)'
    
    # Add zero line for cash reserve (bankruptcy threshold)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=2, alpha=0.8, label='Bankruptcy Line ($0 cash)')
    
    # Formatting
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'{title}\n(Red = Goes Bankrupt, Green = Stays Solvent)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Format y-axis to show currency
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    return fig

def plot_simulation_paths_plotly(simulation_paths, payment, title="Monte Carlo Simulation Paths", show_distressed=True, show_successful=True):
    """Create an interactive Plotly visualization of simulation paths."""
    
    fig = go.Figure()
    
    # Separate distressed and non-distressed simulations
    distressed_sims = [sim for sim in simulation_paths if sim['distressed']]
    non_distressed_sims = [sim for sim in simulation_paths if not sim['distressed']]
    
    # Determine labels based on frequency
    if 'cashflow_frequency' in globals():
        if cashflow_frequency == "Daily":
            time_label = 'Day'
            period_label = 'Days'
        elif cashflow_frequency == "Monthly":
            time_label = 'Month'
            period_label = 'Months'
        else:
            time_label = 'Year'
            period_label = 'Years'
    else:
        time_label = 'Period'
        period_label = 'Time Periods'
    
    # Track if we've added legend entries to avoid duplicates
    added_solvent_legend = False
    added_bankrupt_legend = False
    
    # Plot non-distressed simulations first (background layer) if enabled
    if show_successful:
        for i, sim_data in enumerate(non_distressed_sims):
            path = sim_data['path']
            periods_range = list(range(len(path)))
            fig.add_trace(go.Scatter(
                x=periods_range, 
                y=path,
                mode='lines',
                line=dict(color='rgba(0,128,0,0.4)', width=0.8),  # Semi-transparent green
                name=f'Solvent ({len(non_distressed_sims)})',
                legendgroup='solvent_group',
                showlegend=(not added_solvent_legend),  # Only show legend once
                hovertemplate=f'Solvent Sim %{{text}}<br>{time_label}: %{{x}}<br>Cash Reserve: $%{{y:,.0f}}<extra></extra>',
                text=[f"{sim_data['simulation']}"]*len(periods_range)
            ))
            added_solvent_legend = True
    
    # Plot distressed simulations on top (foreground layer) if enabled
    if show_distressed:
        for i, sim_data in enumerate(distressed_sims):
            path = sim_data['path']
            periods_range = list(range(len(path)))
            fig.add_trace(go.Scatter(
                x=periods_range, 
                y=path,
                mode='lines',
                line=dict(color='rgba(255,0,0,0.8)', width=1.5),  # More opaque and thicker red
                name=f'Bankrupt ({len(distressed_sims)})',
                legendgroup='bankrupt_group',
                showlegend=(not added_bankrupt_legend),  # Only show legend once
                hovertemplate=f'Bankrupt Sim %{{text}}<br>{time_label}: %{{x}}<br>Cash Reserve: $%{{y:,.0f}}<extra></extra>',
                text=[f"{sim_data['simulation']}"]*len(periods_range)
            ))
            added_bankrupt_legend = True
    
    # Plot distressed simulations on top (foreground layer) if enabled
    if show_distressed:
        for sim_data in distressed_sims:
            path = sim_data['path']
            periods_range = list(range(len(path)))
            fig.add_trace(go.Scatter(
                x=periods_range, 
                y=path,
                mode='lines',
                line=dict(color='rgba(255,0,0,0.8)', width=1.5),  # More opaque and thicker red
                name='Distressed',
                legendgroup='distressed',
                showlegend=(sim_data == distressed_sims[0]),  # Only show legend for first trace
                hovertemplate=f'Bankrupt Sim %{{text}}<br>{time_label}: %{{x}}<br>Cash Reserve: $%{{y:,.0f}}<extra></extra>',
                text=[f"{sim_data['simulation']}"]*len(periods_range)
            ))
    
    # Add bankruptcy line (zero cash) using layout shapes instead of trace
    max_periods = max(len(sim['path']) for sim in simulation_paths) if simulation_paths else 5
    
    # Legend names are already set correctly above, no need to update them
    
    # Determine y-axis label
    if 'cashflow_frequency' in globals():
        y_label = 'Cash Reserve ($)'
    else:
        y_label = 'Cash Reserve ($)'
    
    # Update layout with bankruptcy line as shape (won't appear in legend)
    fig.update_layout(
        title=f"{title}<br><sub>Red lines = Go bankrupt (cash < $0), Green lines = Stay solvent</sub>",
        xaxis_title=period_label,
        yaxis_title=y_label,
        hovermode='closest',
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        yaxis=dict(tickformat='$,.0f'),  # Format y-axis here instead
        shapes=[
            dict(
                type="line",
                x0=0,
                y0=0,
                x1=max_periods-1,
                y1=0,
                line=dict(color="black", width=2, dash="solid"),
            )
        ],
        annotations=[
            dict(
                x=max_periods * 0.8,
                y=0,
                text="Bankruptcy Line ($0 cash)",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor="black",
                ax=0,
                ay=-30,
                bgcolor="white",
                bordercolor="black",
                borderwidth=1
            )
        ]
    )
    
    return fig



# --- Simulation Model Selection ---
model_type = st.selectbox(
    "Simulation model:",
    ["Lognormal (Original)", "Markov Chain"]
)

# Markov chain start-state option
markov_start_mode = st.selectbox(
    "Markov start-state:",
    ["Last observed", "Random (uniform)", "Random (weighted by frequency)"],
    help="Choose how the Markov chain picks the initial state for each simulation."
)


def simulate_distress(debt_amount, n_sim=10000, store_paths=False, max_paths_to_store=None, initial_reserve_months=6):
    if model_type == "Markov Chain":
        return simulate_markov_distress(debt_amount, n_sim=n_sim, n_states=3, start_mode=markov_start_mode, 
                                      store_paths=store_paths, max_paths_to_store=max_paths_to_store,
                                      initial_reserve_months=initial_reserve_months)
    
    # Original lognormal model with cash reserve
    debt = debt_amount
    annual_payment = annual_debt_payment(debt, interest_rate, amortization_years)
    payment = convert_to_period_payment(annual_payment, cashflow_frequency)
    
    # Calculate initial reserve (months of payments converted to periods)
    if cashflow_frequency == "Daily":
        reserve_periods = initial_reserve_months * 30  # Approximate days per month
    elif cashflow_frequency == "Monthly":
        reserve_periods = initial_reserve_months
    else:  # Yearly
        reserve_periods = initial_reserve_months / 12
    
    initial_reserve = payment * reserve_periods
    distress_count = 0
    
    # Store simulation paths if requested
    simulation_paths = [] if store_paths else None
    max_sims_to_store = max_paths_to_store if max_paths_to_store is not None else int(n_sim)  # Store all simulations by default
    
    for sim_idx in range(int(n_sim)):
        cashflow = historical_cashflows[-1]
        
        # Initialize cash reserve for this simulation
        cash_reserve = initial_reserve
        
        # Store path for first few simulations (now tracking cash reserve)
        if store_paths and sim_idx < max_sims_to_store:
            reserve_path = [cash_reserve]
        
        distressed = False
        for period in range(int(simulation_period)):
            # Adjust growth rate for frequency (daily/monthly growth should be smaller)
            if cashflow_frequency == "Daily":
                period_growth = np.random.normal(mu/365, sigma/np.sqrt(365))
            elif cashflow_frequency == "Monthly":
                period_growth = np.random.normal(mu/12, sigma/np.sqrt(12))
            else:  # Yearly
                period_growth = np.random.normal(mu, sigma)
            
            cashflow *= np.exp(period_growth)
            net_cashflow = cashflow - payment
            
            # Update cash reserve
            cash_reserve += net_cashflow
            
            # Check for distress (negative cash reserve)
            if cash_reserve < 0:
                distress_count += 1
                distressed = True
                if store_paths and sim_idx < max_sims_to_store:
                    reserve_path.append(cash_reserve)  # Record the negative balance
                break
                
            # Store cash reserve for this period
            if store_paths and sim_idx < max_sims_to_store:
                reserve_path.append(cash_reserve)
        
        # Store the complete path for this simulation
        if store_paths and sim_idx < max_sims_to_store:
            simulation_paths.append({
                'path': reserve_path,
                'distressed': distressed,
                'simulation': sim_idx + 1
            })
    
    distress_prob = distress_count / n_sim
    if store_paths:
        return distress_prob, payment, simulation_paths
    return distress_prob, payment

if mode == "Texas BBQ Restaurant Demand":
    # --- Texas BBQ Restaurant Demand Simulation (with ML integration) ---
    st.header("Texas BBQ Restaurant Demand Prediction")
    ml_mode = False
    feature_cols = []
    if uploaded_file is not None:
        df = pd.read_excel(uploaded_file)
        st.write("Preview of uploaded data:")
        st.write(df)
        if len(df.columns) > 1:
            st.markdown("#### Machine Learning Demand Prediction")
            target_col = st.selectbox("Select demand column (target):", df.columns)
            feature_cols = st.multiselect(
                "Select feature columns (inputs):",
                [col for col in df.columns if col != target_col],
                default=[col for col in df.columns if col != target_col]
            )
            ml_mode = len(feature_cols) > 0
            if ml_mode:
                X = df[feature_cols]
                y = df[target_col]
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                st.write("Test set predictions vs. actual:")
                y_pred = model.predict(X_test)
                st.write(pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}))
                st.markdown("#### Predict demand for a new day")
                input_data = {}
                for col in feature_cols:
                    val = st.number_input(f"Value for {col}", value=float(X[col].mean()))
                    input_data[col] = val
                input_df = pd.DataFrame([input_data])
                predicted_demand = model.predict(input_df)[0]
                st.success(f"Predicted demand for input features: **{predicted_demand:.2f} meals**")
                # Use predicted demand for optimization
                cost_per_meal = st.number_input("Cost per meal ($)", min_value=0.0, value=5.0, step=0.1)
                price_per_meal = st.number_input("Sale price per meal ($)", min_value=0.0, value=15.0, step=0.1)
                prep_range = np.arange(int(predicted_demand * 0.5), int(predicted_demand * 1.5) + 1)
                profit_results = []
                for prep in prep_range:
                    sold = min(prep, predicted_demand)
                    profit = sold * price_per_meal - prep * cost_per_meal
                    profit_results.append(profit)
                profit_results = np.array(profit_results)
                best_idx = np.argmax(profit_results)
                best_prep = prep_range[best_idx]
                best_profit = profit_results[best_idx]
                st.info(f"ML Model Suggests: Prepare **{best_prep}** meals for max expected profit (${best_profit:.2f})")
                st.line_chart(profit_results, use_container_width=True)
                st.caption("Chart: Expected profit vs. number of meals prepared")
    if not ml_mode and (uploaded_file is None or len(df.columns) <= 1):
        if excel_data is not None:
            demand_hist = np.array(excel_data)
        else:
            demand_hist = st.text_area(
                "Enter historical daily demand (meals sold, comma separated)",
                "100,120,130,110,140",
                key="bbq_demand_hist_text_area_fallback"
            )
            demand_hist = np.array([float(x) for x in demand_hist.split(",")])
        days = st.number_input("Days to simulate", 1, 60, 30, key="bbq_days_to_simulate")
        simulations = st.number_input("Number of simulations", 100, 10000, 1000, key="bbq_num_simulations")
        cost_per_meal = st.number_input("Cost per meal ($)", min_value=0.0, value=5.0, step=0.1, key="bbq_cost_per_meal")
        price_per_meal = st.number_input("Sale price per meal ($)", min_value=0.0, value=15.0, step=0.1, key="bbq_price_per_meal")
        if st.button("Run Simulation"):
            # Visualization options for BBQ simulation
            show_demand_paths = st.checkbox("Show individual demand simulations", value=False)
            
            with st.spinner("Running BBQ demand simulation..."):
                # BBQ demand simulation: find optimal meals to prepare
                # Use bootstrap sampling from historical demand for each simulated day
                demand_samples = np.random.choice(demand_hist, size=(int(simulations), int(days)), replace=True)
                
                # Try different prep amounts and calculate expected profit
                min_prep = max(1, int(np.floor(np.min(demand_hist))))
                max_prep = int(np.ceil(np.max(demand_hist) * 1.5))
                prep_range = np.arange(min_prep, max_prep + 1)
                profit_results = []
                for prep in prep_range:
                    sold = np.minimum(prep, demand_samples)
                    profit = sold * price_per_meal - prep * cost_per_meal
                    avg_profit = np.mean(profit)
                    profit_results.append(avg_profit)
                profit_results = np.array(profit_results)
                best_idx = np.argmax(profit_results)
                best_prep = prep_range[best_idx]
                best_profit = profit_results[best_idx]
                sold = np.minimum(best_prep, demand_samples)
                waste = np.maximum(0, best_prep - demand_samples)
                avg_sold = np.mean(sold)
                avg_waste = np.mean(waste)
                
            # Display results
            st.success(f"Optimal number of meals to prepare per day: **{best_prep}**")
            st.info(f"Expected average daily profit: **${best_profit:,.2f}**")
            st.info(f"Average meals sold per day: **{avg_sold:.2f}**")
            st.info(f"Average meals wasted per day: **{avg_waste:.2f}**")
            
            # Profit optimization chart
            st.subheader("Profit Optimization")
            st.line_chart(profit_results, use_container_width=True)
            st.caption("Chart: Expected profit vs. number of meals prepared")
            
            # Show individual demand simulations if requested
            if show_demand_paths:
                st.subheader("Individual Demand Simulations")
                max_sims_show = min(20, int(simulations))
                
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # Plot first few simulations
                for i in range(max_sims_show):
                    days_range = list(range(1, int(days) + 1))
                    ax.plot(days_range, demand_samples[i], alpha=0.5, linewidth=1)
                
                # Add average demand line
                avg_demand = np.mean(demand_samples, axis=0)
                ax.plot(days_range, avg_demand, 'r-', linewidth=3, label=f'Average Demand')
                
                # Add optimal prep line
                ax.axhline(y=best_prep, color='black', linestyle='--', linewidth=2, 
                          label=f'Optimal Prep: {best_prep} meals')
                
                ax.set_xlabel('Day')
                ax.set_ylabel('Meals Demanded')
                ax.set_title(f'Daily Demand Simulations (showing {max_sims_show} of {simulations:,} simulations)')
                ax.grid(True, alpha=0.3)
                ax.legend()
                
                st.pyplot(fig)
                st.caption(f"Individual demand paths for {max_sims_show} simulations")
        else:
            st.info("Enter your parameters and click 'Run Simulation'.")
else:
    # Initialize session state for simulation results
    if 'simulation_results' not in st.session_state:
        st.session_state.simulation_results = None
    
    # Add button to clear cached results
    if st.button("🔄 Clear Cached Results", help="Clear previous simulation results and run fresh"):
        st.session_state.simulation_results = None
        st.rerun()
    
    if st.button("Run Simulation"):
        if mode == "Business Cashflow":
            # Add visualization options
            st.subheader("Simulation Options")
            show_paths = st.checkbox("Show simulation paths visualization", value=True, key="show_paths_initial")
            
            if show_paths:
                col1, col2 = st.columns(2)
                
                with col1:
                    chart_type = st.selectbox("Chart type:", ["Interactive (Plotly)", "Static (Matplotlib)"], index=0, key="chart_type_initial")
                
                with col2:
                    # User control for number of paths to visualize
                    max_paths_option = st.selectbox(
                        "Number of simulation paths to visualize:",
                        ["All simulations", "1,000", "500", "100", "50", "Custom"],
                        index=2,  # Default to 500
                        key="max_paths_initial"
                    )
                
                if max_paths_option == "All simulations":
                    max_paths = int(simulations)
                    if int(simulations) > 1000:
                        st.warning(f"⚠️ Plotting {simulations:,} simulations may be slow and hard to read. Consider using fewer paths for better performance.")
                elif max_paths_option == "Custom":
                    max_paths = st.number_input(
                        "Enter number of paths to visualize:",
                        min_value=1, 
                        max_value=int(simulations), 
                        value=min(500, int(simulations)),
                        step=1,
                        key="custom_paths_initial"
                    )
                else:
                    max_paths = min(int(max_paths_option.replace(",", "")), int(simulations))
            
            # Run simulation with path storage if visualization is requested
            if show_paths:
                with st.spinner("Running Monte Carlo simulation and generating visualization..."):
                    distress_prob, payment, simulation_paths = simulate_distress(debt_amount, simulations, store_paths=True, 
                                                                                max_paths_to_store=max_paths, 
                                                                                initial_reserve_months=initial_reserve_months)
                    
                    # Store results in session state
                    st.session_state.simulation_results = {
                        'distress_prob': distress_prob,
                        'payment': payment,
                        'simulation_paths': simulation_paths,
                        'mode': mode,
                        'model_type': model_type,
                        'simulations': simulations,
                        'simulation_period': simulation_period,
                        'cashflow_frequency': cashflow_frequency,
                        'chart_type': chart_type,
                        'initial_reserve_months': initial_reserve_months,
                        'debt_amount': debt_amount
                    }
            else:
                with st.spinner("Running Monte Carlo simulation..."):
                    distress_prob, payment = simulate_distress(debt_amount, simulations, store_paths=False, 
                                                             initial_reserve_months=initial_reserve_months)
                    
                    # Store results in session state (without paths)
                    st.session_state.simulation_results = {
                        'distress_prob': distress_prob,
                        'payment': payment,
                        'simulation_paths': None,
                        'mode': mode,
                        'simulations': simulations,
                        'simulation_period': simulation_period,
                        'cashflow_frequency': cashflow_frequency,
                        'initial_reserve_months': initial_reserve_months,
                        'debt_amount': debt_amount
                    }
    
    # Display results if we have them
    if st.session_state.simulation_results is not None:
        results = st.session_state.simulation_results
        
        # Calculate initial reserve amount for display
        reserve_months = results.get('initial_reserve_months', 6)
        if results['cashflow_frequency'] == "Daily":
            reserve_periods = reserve_months * 30
        elif results['cashflow_frequency'] == "Monthly":
            reserve_periods = reserve_months
        else:  # Yearly
            reserve_periods = reserve_months / 12
        initial_cash_reserve = results['payment'] * reserve_periods
        
        # Display basic results
        if results['cashflow_frequency'] == "Daily":
            st.success(f"Probability of Bankruptcy over {int(results['simulation_period'])} days: **{results['distress_prob']:.2%}**")
            st.info(f"Daily Debt Payment Required: **${results['payment']:,.2f}**")
            st.info(f"Starting Cash Reserve: **${initial_cash_reserve:,.0f}** ({reserve_months} months of payments)")
            st.info(f"Annual Debt Payment: **${results['payment']*365:,.0f}**")
        elif results['cashflow_frequency'] == "Monthly":
            st.success(f"Probability of Bankruptcy over {int(results['simulation_period'])} months: **{results['distress_prob']:.2%}**")
            st.info(f"Monthly Debt Payment Required: **${results['payment']:,.0f}**")
            st.info(f"Starting Cash Reserve: **${initial_cash_reserve:,.0f}** ({reserve_months} months of payments)")
            st.info(f"Annual Debt Payment: **${results['payment']*12:,.0f}**")
        else:  # Yearly
            st.success(f"Probability of Bankruptcy over {int(results['simulation_period'])} years: **{results['distress_prob']:.2%}**")
            st.info(f"Annual Debt Payment: **${results['payment']:,.0f}**")
            st.info(f"Starting Cash Reserve: **${initial_cash_reserve:,.0f}** ({reserve_months} months of payments)")
            st.info(f"Monthly Debt Payment: **${results['payment']/12:,.2f}**")
        
        # Show visualization if we have simulation paths
        if results['simulation_paths'] is not None:
            st.subheader("Monte Carlo Simulation Visualization")
            
            # Visualization controls (these can change without rerunning simulation)
            col1, col2 = st.columns(2)
            with col1:
                chart_type = st.selectbox("Chart type:", ["Interactive (Plotly)", "Static (Matplotlib)"], 
                                        index=0 if results.get('chart_type') == "Interactive (Plotly)" else 1,
                                        key="chart_type_display")
            with col2:
                st.write("") # Spacer
            
            # Toggle controls for showing/hiding different outcomes
            st.markdown("**Visualization Filters:**")
            col3, col4, col5 = st.columns(3)
            
            with col3:
                show_distressed = st.checkbox("Show distressed paths", value=True, 
                                            key="show_distressed_display",
                                            help="Display red paths that lead to distress/default")
            
            with col4:
                show_successful = st.checkbox("Show successful paths", value=True, 
                                            key="show_successful_display",
                                            help="Display green paths that remain solvent")
            
            with col5:
                if not show_distressed and not show_successful:
                    st.error("⚠️ Must show at least one path type!")
                    show_successful = True  # Force at least one to be shown
            
            simulation_paths = results['simulation_paths']
            payment = results['payment']
            
            if len(simulation_paths) == int(results['simulations']):
                st.write(f"📊 Showing **all {len(simulation_paths):,}** simulations")
            else:
                st.write(f"📊 Showing **{len(simulation_paths):,}** out of {results['simulations']:,} simulations")
            
            distressed_count = sum(1 for sim in simulation_paths if sim['distressed'])
            successful_count = len(simulation_paths) - distressed_count
            
                # Show counts based on what's being displayed
            display_info = []
            if show_distressed and distressed_count > 0:
                display_info.append(f"🔴 {distressed_count:,} bankrupt")
            if show_successful and successful_count > 0:
                display_info.append(f"🟢 {successful_count:,} solvent")
            
            if display_info:
                st.write(f"**Currently showing:** {', '.join(display_info)}")
            else:
                st.warning("No simulation paths to display with current filter settings.")
                
            # Performance warning for large datasets
            if len(simulation_paths) > 2000:
                st.info("🚀 **Performance tip**: Chart may take a moment to render with this many simulation paths.")
            
            # Generate and display the chart
            if display_info:  # Only show chart if there are paths to display
                model_type = results.get('model_type', 'Unknown')
                
                if chart_type == "Interactive (Plotly)":
                    try:
                        fig = plot_simulation_paths_plotly(simulation_paths, payment, 
                                                         f"Monte Carlo Cashflow Simulation ({model_type})",
                                                         show_distressed=show_distressed,
                                                         show_successful=show_successful)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Plotly visualization failed: {e}. Falling back to matplotlib.")
                        fig = plot_simulation_paths(simulation_paths, payment, 
                                                  f"Monte Carlo Cashflow Simulation ({model_type})",
                                                  show_distressed=show_distressed,
                                                  show_successful=show_successful)
                        st.pyplot(fig)
                else:
                    fig = plot_simulation_paths(simulation_paths, payment, 
                                              f"Monte Carlo Cashflow Simulation ({model_type})",
                                              show_distressed=show_distressed,
                                              show_successful=show_successful)
                    st.pyplot(fig)
                
                # Additional insights
                st.subheader("Simulation Analysis")
                
                # Create metrics based on what's being shown
                if show_distressed and show_successful:
                    # Show both - standard analysis
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Sample Distress Rate", f"{distressed_count}/{len(simulation_paths)}", 
                                 f"{distressed_count/len(simulation_paths):.1%}")
                    with col2:
                        if successful_count > 0:
                            avg_final_cashflow = np.mean([sim['path'][-1] for sim in simulation_paths if not sim['distressed']])
                            st.metric("Avg Final Cashflow (Successful)", f"${avg_final_cashflow:,.0f}")
                
                elif show_distressed and not show_successful:
                    # Analyzing only distressed paths
                    st.error("🔍 **Analyzing Bankruptcy Scenarios Only**")
                    if distressed_count > 0:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            avg_distress_time = np.mean([len(sim['path']) for sim in simulation_paths if sim['distressed']])
                            period_label = results['cashflow_frequency'].lower() + "s" if results['cashflow_frequency'] != "Daily" else "days"
                            st.metric("Avg Time to Bankruptcy", f"{avg_distress_time:.1f}", help=f"Average {period_label} before bankruptcy occurs")
                        with col2:
                            min_distress_time = min([len(sim['path']) for sim in simulation_paths if sim['distressed']])
                            st.metric("Fastest Bankruptcy", f"{min_distress_time}", help=f"{period_label} until first bankruptcy in sample")
                        with col3:
                            final_reserves = [sim['path'][-1] for sim in simulation_paths if sim['distressed']]
                            avg_final_debt = abs(np.mean(final_reserves)) if final_reserves else 0
                            st.metric("Avg Cash Deficit at Bankruptcy", f"-${avg_final_debt:,.0f}")
                
                elif show_successful and not show_distressed:
                    # Analyzing only successful paths
                    st.success("🔍 **Analyzing Successful Scenarios Only**")
                    if successful_count > 0:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            final_cashflows = [sim['path'][-1] for sim in simulation_paths if not sim['distressed']]
                            avg_final_successful = np.mean(final_cashflows)
                            st.metric("Avg Final Cashflow", f"${avg_final_successful:,.0f}")
                        with col2:
                            max_final_cashflow = max(final_cashflows)
                            st.metric("Best Case Final Cashflow", f"${max_final_cashflow:,.0f}")
                        with col3:
                            min_final_cashflow = min(final_cashflows)
                            st.metric("Worst Case (Still Successful)", f"${min_final_cashflow:,.0f}")
    else:
        st.info("Enter your parameters and click 'Run Simulation'.")


st.markdown("---")

# Visualization Features Section
st.markdown("### 📊 Visualization Features")
st.markdown("""
**New Monte Carlo Visualization Options:**
- **Individual Simulation Paths**: See how each simulation evolves over time
- **Interactive Charts**: Hover over paths to see detailed information (requires plotly)
- **Risk Analysis**: Visual distinction between distressed (red) and successful (green) scenarios
- **Selective Display**: Toggle to show/hide distressed or successful paths for focused analysis
- **Payment Threshold**: Clear visualization of the debt payment requirement
- **Dynamic Analysis**: Specialized insights when filtering by outcome type
- **Summary Statistics**: Key metrics from the simulation sample

**For Business Cashflow Mode:**
- **Flexible Time Periods**: Choose daily, monthly, or yearly cashflow analysis
- **Business Purchase Structure**: Enter purchase price and down payment percentage
- **Automatic Debt Calculation**: Debt = Purchase Price - Down Payment
- **Custom Debt Override**: Option to use custom debt amount if needed
- **Complete Financing Summary**: See purchase price, down payment, debt, and payments
- **Cash Reserve Modeling**: Realistic bankruptcy simulation with cash buffer
- **Reserve Evolution**: Track cash reserves over time instead of instant bankruptcy
- **Configurable Buffer**: Set initial cash reserves (months of debt payments)

**For BBQ Restaurant Mode:**
- Individual daily demand simulations
- Profit optimization curves
- Average demand trends
""")

st.markdown("---")

if mode == "Texas BBQ Restaurant Demand":
    st.markdown("💡 **Tip**: Use actual historical data for more realistic predictions.")
else:
    st.markdown("💡 **Tips**: You can use actual cashflows from your business for more accurate simulation.")

st.markdown("""
**📦 Requirements for Enhanced Visualizations:**
- For interactive charts: `pip install plotly`
- For static charts: `pip install matplotlib` (usually included with most Python installations)
""")

# Add expandable section for technical details
with st.expander("🔧 Technical Details"):
    st.markdown("""
    **Visualization Options:**
    - **All Simulations**: Plot every single simulation path (may be slow for large datasets)
    - **Preset Limits**: Choose from 50, 100, 500, or 1,000 paths for optimal performance
    - **Custom**: Set your own number of paths to visualize
    - Interactive charts fall back to static if plotly is not available
    - Performance warnings shown for very large datasets
    
    **Simulation Methods:**
    - **Lognormal Model**: Uses historical cashflow volatility and growth
    - **Markov Chain**: Models state transitions based on historical patterns
    """)