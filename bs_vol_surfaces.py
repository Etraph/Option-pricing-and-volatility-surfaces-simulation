import numpy as np
import scipy.stats as ss
import matplotlib.pyplot as plt
from FMNM.BS_pricer import BS_pricer
from FMNM.Parameters import Option_param
from FMNM.Processes import Diffusion_process
from IPython.display import display
import sympy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata


def display_matrix(m):
    display(sympy.Matrix(m))
    
import matplotlib.pyplot as plt
import sympy

sympy.init_printing()
    
# --------------------------
# Black-Scholes Monte Carlo
# --------------------------

S0 = 100.0  # spot stock price
K = 100.0  # strike
T = 1.0  # maturity
r = 0.1  # risk free rate
sig = 0.2  # diffusion coefficient or volatility
np.random.seed(seed=44)  # seed for random number generation
N = 10000000  # Number of random variables

W = ss.norm.rvs((r - 0.5 * sig**2) * T, np.sqrt(T) * sig, N)
S_T = S0 * np.exp(W)

call = np.mean(np.exp(-r * T) * np.maximum(S_T - K, 0))
put = np.mean(np.exp(-r * T) * np.maximum(K - S_T, 0))
call_err = ss.sem(np.exp(-r * T) * np.maximum(S_T - K, 0))  # standard error
put_err = ss.sem(np.exp(-r * T) * np.maximum(K - S_T, 0))  # standard error
print("Call price: {}, with error: {}".format(call, call_err))
# print("Put price: {}, with error: {}".format(put, put_err))
### BS_pricer

# Creates the object with the parameters of the option
opt_param = Option_param(S0=100, K=100, T=1, exercise="European", payoff="call")
# Creates the object with the parameters of the process
diff_param = Diffusion_process(r=0.1, sig=0.2)
# Creates the pricer object
BS = BS_pricer(opt_param, diff_param)
 

print("Call price formula: {}:".format(BS.closed_formula()))
print("Call price Fourier: {}:".format(BS.Fourier_inversion()))


# BS.MC(N=30000000, Err=True, Time=True)
# output is: price, standard error and execution time
# BS.mesh_plt()  
# BS_surface =  BS.mesh
'''
Call price: 13.263338006636662, with error: 0.005093638687208466
Call price formula: 13.269676584660893:
Call price Fourier: 13.269676584660623:
'''
# ------------------------------------
# Implied volatility - Newton-Raphson
# ------------------------------------

import scipy.optimize as scpo
def implied_volatility(price, S0, K, T, r, payoff="call", method="fsolve", disp=True):
    """Returns Implied volatility
    methods:  fsolve (default) or brent
    """

    def obj_fun(vol):
        return price - BS.BlackScholes(payoff=payoff, S0=S0, K=K, T=T, r=r, sigma=vol)

    if method == "brent":
        x, r = scpo.brentq(obj_fun, a=1e-15, b=500, full_output=True)
        if r.converged == True:
            return x
    if method == "fsolve":
        X0 = [0.1, 0.5, 1, 3]  # set of initial guess points
        for x0 in X0:
            x, _, solved, _ = scpo.fsolve(obj_fun, x0, full_output=True, xtol=1e-8)
            if solved == 1:
                return x[0]

    if disp == True:
        print("Strike", K)
    return -1

import plotly.graph_objects as go
T = 1
S0 = 100
K = 100
IV_BS = []
strikes = np.arange(70, 151, 1)  # strike grid
opt_param = Option_param(S0=S0, K=K, T=T, v0=0.04, exercise="European", payoff="call")
sigmas = np.linspace(0.01,0.7,50)
diff_param = [Diffusion_process(r=0.1, sig=sig) for sig in sigmas]

BS = [BS_pricer(opt_param, diff_param[i]) for i in range(len(sigmas)) ] 
BS_prices = [BS[i].closed_formula() for i in range(len(sigmas))] 
# Create Plotly figure
fig = go.Figure()

# Add line trace for BS prices
fig.add_trace(go.Scatter(
    x=sigmas,
    y=BS_prices,
    mode='lines',
    name="Option Price vs Implied vol",
    line=dict(color='blue', width=2)
))

# Customize layout
fig.update_layout(
    title="Option Prices vs. Sigma",
    xaxis_title="Implied Volatility (Sigma)",
    yaxis_title="Option Price",
    width=800,
    height=500,
    font=dict(size=14),
    margin=dict(l=50, r=50, t=50, b=50),
    paper_bgcolor="white",
    plot_bgcolor="white",
    showlegend=True,
    title_font=dict(size=18),
    xaxis=dict(showline=True, linewidth=1, linecolor='black'),
    yaxis=dict(showline=True, linewidth=1, linecolor='black'),
)

fig.show()

T = 1
S0 = 100
K = 100
IV_BS = []
strikes = np.arange(70, 151, 1)  # strike grid
opt_param = Option_param(S0=S0, K=strikes, T=T, v0=0.04, exercise="European", payoff="call")

diff_param = Diffusion_process(r=0.1, sig=sig)

BS = BS_pricer(opt_param, diff_param)
BS_prices = BS.closed_formula()


for i in range(len(strikes)):
    IV_BS.append(implied_volatility(BS_prices[i], S0=100, K=strikes[i], T=T, r=0.1))
fig = plt.figure(figsize=(16, 4))
ax1 = fig.add_subplot(121)
ax2 = fig.add_subplot(122)
ax1.plot(np.log(strikes/S0), BS_prices, label="BS")

ax1.set_title("Prices BS")
ax1.set_xlabel("Log-Moneyness")
ax1.set_ylabel("Price")
ax2.plot(np.log(strikes/S0), np.round(IV_BS,4), label="BS")
ax2.set_title("Implied volatilities")
ax2.set_xlabel("Log-Moneyness")
ax2.set_ylabel("Imp Vol")
ax1.legend()
ax2.legend()
plt.show()

'''
Given two European call options on the same stock, this procedure should yield two corresponding volatility estimates of implied volatilities according to two distinct BS equations. Clearly there is no reason a priori for the implied volatilities solutions of that system to coincide across different strike prices and different maturities.

However in the standard Black-Scholes model the value of the parameter σ should be unique for a given stock S. This contradiction between a model and market data is motivating the development of more sophisticated stochastic volatility models.'''

prices = pd.DataFrame([strikes, BS_prices]).transpose()
prices.columns = ['strike', 'price']
prices['curvature'] = (-2 * prices['price'] +
                       prices['price'].shift(1) +
                       prices['price'].shift(-1)) / 1**2
# And plotting
fig = plt.figure()
ax = fig.add_subplot(111)
plt.ylabel('Call Price')
ax2 = ax.twinx()

ax.plot(strikes, BS_prices, label='Option Prices')
ax2.plot(prices['strike'], prices['curvature'], label='$d^2C/dK^2 (\sim pdf)$', color='orange')

ax.legend(loc="center right")
ax2.legend(loc="upper right")
plt.xlabel('Strikes (K)')
plt.ylabel('$f_\\tau(K)$')
plt.title('Risk-neutral PDF, $f_\mathbb{Q}(K, \tau)$')

# Realised implied volatility surfaces

# Define function to get closest indices
def closest_indeces(array, values):
    X, Y = np.meshgrid(array, values)
    Z = np.abs(X - Y)
    index = np.argmin(Z, axis=1)
    return index

# Define the target date to process
TARGET_DATE = "2023 11 01"
# TARGET_DATE = "2023 11 01"
# -------------------------------------
# 1: Load and Clean Implied Volatility
# -------------------------------------

file_path = r"SP500data.xlsx"
df = pd.read_excel(file_path, sheet_name=None)
df["0_spot"]
key_list = list(df.keys())

for key in key_list:
    if df[key].empty:
        df.pop(key)
        df["0_spot"] = df["0_spot"].drop(columns=[key[:-1] + "_Forward"])
    else:
        df[key] = df[key].drop(columns="Unnamed: 0")

dates_dict = {key: [x for x in df[key]["DATE"].to_list() if x is not np.nan] for key in df.keys()}
dict_appearances = {date: [key for key in df.keys() if date in dates_dict[key]] for date in dates_dict["0_spot"]}
dict_num_app = {date: len(dict_appearances[date]) for date in dates_dict["0_spot"]}

# Load hyperparameters if any and initialize parameters dataframe
# hyper_params_dict = np.load("dict_hyperparams.npy", allow_pickle=True).item()
parameters_df = pd.DataFrame()

# Process only for the specified date
if TARGET_DATE in dict_appearances.keys():
    choosen_date = TARGET_DATE
    print("Processing data for date:", choosen_date)

    # Initialize variables for chosen date
    relevant_dataframes = {}
    compact_dataframe = pd.DataFrame(columns=["Relative_Strike"])
    N = len(dict_appearances[choosen_date][1:])
    tenors = np.zeros(N)
    months = np.zeros(N)
    vol_surf = np.zeros([15, N])
    strike_grid = np.zeros([15, N])

    # Get spot and forward values for the chosen date
    spot = df["0_spot"]["Spots"].values[df["0_spot"]["DATE"].to_list().index(choosen_date)]
    forwards = np.array(
        df["0_spot"][df["0_spot"]["DATE"] == choosen_date]
        .reset_index(drop=True)
        .loc[0]
        .dropna()
        .to_list()[2:]
    )
    
    # Extract volatilities and strikes for each tenor
    for i, key in enumerate(dict_appearances[choosen_date][1:]):
        index = pd.Index(df[key]["DATE"]).get_loc(choosen_date)
        relevant_data = df[key][index + 1 : index + 16].drop(columns="DATE")
        
        months[i] = int(key[:-1])
        tenors[i] = int(key[:-1]) / 12
        vol_surf[:, i] = np.array(relevant_data["Unnamed: 3"].to_list())
        strike_grid[:, i] = relevant_data["Unnamed: 4"].to_numpy()

        # Update compact dataframe
        relevant_data.columns = [
            "Relative_Strike",
            "Vol_" + str(key),
            "Forw_" + str(key),
        ]
        relevant_dataframes[key] = relevant_data
        compact_dataframe = pd.merge(compact_dataframe, relevant_data, "outer")
    # Plot Volatility Surface for SP500 (from 3rd strike onward)
    X, Y = np.meshgrid(tenors, strike_grid[2:, 0])  # Correct the grid shape


    # Interpolation setup for implied volatility grid
    values = vol_surf.flatten().reshape(15 * N, 1)
    strikes = strike_grid.reshape(15 * N, 1)
    repeat_tenors = np.tile(tenors, [1, 15]).reshape(15 * N, 1)
    input = np.concatenate([strikes, repeat_tenors], axis=1)
    X = np.linspace(np.min(strikes), np.max(strikes), 1000)
    strikes_step = X[1] - X[0]
    Y = np.linspace(np.min(tenors), np.max(tenors))
    base_x, base_y = np.meshgrid(X, Y)
    new_base_x = base_x.reshape(len(X) * len(Y), 1)
    new_base_y = base_y.reshape(len(X) * len(Y), 1)
    base = np.concatenate([new_base_x, new_base_y], axis=1)
    f = griddata(input, values, base, method="cubic").reshape(np.shape(base_x))

    # Calculate and plot skew
    skew_surf = (f[:, 1:] - f[:, :-1]) / strikes_step
    X_skew, Y_skew = base_y[:, 1:], base_x[:, :-1]


    # Forward, Spot, Min, and WoW Skew Lines
    time_line = X_skew[:, 0].reshape(len(X_skew))
    forwards_line = np.interp(time_line, tenors, forwards).reshape(np.shape(time_line))
    spot_line = np.array([spot for _ in time_line]).reshape(np.shape(time_line))
    wow = X[400]  # Specific strike level for WoW
    wow_line = np.array([wow for _ in time_line]).reshape(np.shape(time_line))
    min_index = np.argmin(f, axis=1) + 25
    min_line = np.array([X[i] for i in min_index])

    # Plot skew lines
    # fig, ax = plt.subplots(figsize=(20, 12))
    skew_indeces_forward = np.array([closest_indeces(Y_skew[i], forwards_line[i]) for i in range(len(Y_skew))])
    skew_indeces_spot = np.array([closest_indeces(Y_skew[i], spot_line[i]) for i in range(len(Y_skew))])
    skew_indeces_wow = np.array([closest_indeces(Y_skew[i], wow_line[i]) for i in range(len(Y_skew))])

    min_skew_line = np.array([skew_surf[i, min_index[i]] for i in range(len(Y_skew))]).reshape(np.shape(time_line))
    skew_line = np.array([skew_surf[i, skew_indeces_forward[i]] for i in range(len(Y_skew))]).reshape(np.shape(time_line))
    spot_skew_line = np.array([skew_surf[i, skew_indeces_spot[i]] for i in range(len(Y_skew))]).reshape(np.shape(time_line))
    wow_skew_line = np.array([skew_surf[i, skew_indeces_wow[i]] for i in range(len(Y_skew))]).reshape(np.shape(time_line))

    # plt.plot(time_line, wow_skew_line, label="atm skew")
    # plt.title("ATM SKEW SP500")
    # plt.legend()
    # plt.show()

    
else:
    print(f"Target date {TARGET_DATE} not found in data.")
    
import plotly.graph_objects as go

# Volatility Surface (original data)
vol_surface_fig = go.Figure()

vol_surface_fig.add_trace(go.Surface(
    z=vol_surf[2:],  # Exclude the first two strike levels if necessary
    x=tenors,
    y=np.log(strike_grid[2:, 0]/spot),
    colorscale="Viridis",
    colorbar=dict(title="Implied Volatility")
))

vol_surface_fig.update_layout(
    title="SP500 Implied Volatility Surface",
    scene=dict(
        xaxis_title="Maturity (Years)",
        yaxis_title="Strike Price",
        zaxis_title="Implied Volatility",
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=0.8)
        )
    ),
    width=800,
    height=600
)
vol_surface_fig.show()

# Interpolated Volatility Surface
interp_surface_fig = go.Figure()

interp_surface_fig.add_trace(go.Surface(
    z=f,
    x=base_y,
    y=np.log(base_x/spot),
    colorscale="Viridis",
    colorbar=dict(title="Interpolated Implied Volatility")
))

interp_surface_fig.update_layout(
    title="SP500 Interpolated Implied Volatility Surface",
    scene=dict(
        xaxis_title="Maturities",
        yaxis_title="Strikes",
        zaxis_title="Implied Volatility",
        camera=dict(
            eye=dict(x=1.2, y=1.2, z=1.2)
        )
    ),
    width=800,
    height=600
)
interp_surface_fig.show()
one_year_maturity = pd.DataFrame(vol_surf).set_axis(np.log(strike_grid[:, 0]/spot),axis=0).set_axis(tenors,axis=1).iloc[:,5]


# ATM Skew Line
atm_skew_fig = go.Figure()

atm_skew_fig.add_trace(go.Scatter(
    x=one_year_maturity.index,
    y=one_year_maturity.values,
    mode='lines',
    name="implied vol",
    line=dict(color='blue')
))

atm_skew_fig.update_layout(
    title="S&P500 option prices plotted against strike prices (T=1)",
    xaxis_title="Strikes",
    yaxis_title="Implied Vol",
    width=800,
    height=400
)
atm_skew_fig.show()


# ATM Skew Line
atm_skew_fig = go.Figure()

atm_skew_fig.add_trace(go.Scatter(
    x=time_line,
    y=wow_skew_line,
    mode='lines',
    name="ATM skew",
    line=dict(color='blue')
))

atm_skew_fig.update_layout(
    title="ATM Skew SP500",
    xaxis_title="Time (Years)",
    yaxis_title="Skew",
    width=800,
    height=400
)
atm_skew_fig.show()

'''
The resulting figures represent an estimation of the implied volatility surface for European option (Call options) on SP500. As observed in the above figures the volatility surface can exhibit a smile phenomenon, in which implied volatility is higher at a given end (or at both ends) of the range of strikes price values.

When reading option prices on the volatility scale (implied vol surfaces) the smile phenomenon shows that the BS formula tends to underprice extreme events for which the underlying asset price S_T is far away from the strike price K. In that sense the BS formula which is modeling asset returns using Gaussian distribution tails, tends to underestimate the probability of extreme events which we can also see in the risk-neutral densities we estimated above for the BS model.

As the constant volatility assumption in the Black-Scholes model does not appear to be satisfactory due to the existence of volatility smiles, it can be more interesting to consider models where the volatility is it self a random process. This motivates the introduction of several classes of models that exhibit non-constant implied volatility surfaces and the risk-neutral densities are capable of reproducing some tail distributions.
'''
