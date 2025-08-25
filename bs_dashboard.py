import numpy as np
from scipy.stats import norm
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sb
# -----------------------------------------------------------------------
# First output either call or put price given all parameters and market
# -----------------------------------------------------------------------
def BS_Price(S,K,sigma,r,T, option_type = 'call'):
    
    d1 = (np.log(S/K) + (r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    
    if option_type =='call':
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
# --------------------------------------------------------------------------------------
# Next output a dictionnary of the greeks, directly accessible using their closed forms
# --------------------------------------------------------------------------------------
def BS_Greeks(S,K,sigma,r,T, option_type = 'call'):

    d1 = (np.log(S/K) + (r+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    Delta = norm.cdf(d1) if option_type == 'call' else -norm.cdf(-d1)
    
    Gamma = norm.cdf(d1)/(S*sigma*np.sqrt(T))
    
    Vega = S*norm.cdf(d1)*np.sqrt(T)
    
    Theta = -S*norm.cdf(d2)*sigma/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2 if option_type == 'call' else -d2)
    
    rho = K*T*np.exp(-r*T)*norm.cdf(d2) if option_type== 'call' else -K*T*np.exp(-r*T)*norm.cdf(-d2)

    return {'Delta':Delta,'Gamma':Gamma,
            'Vega':Vega/100, 'Theta':Theta/365, 'rho':rho/100}

def greeks_heatmaps(greek_name,S,K,sigma,r,option_type,M):
    S_axis = np.linspace(K-10, K+10, 50)
    T_axis = np.linspace(1/365,M/365,50)
    r_axis = np.linspace(0,0.5,50)
    
    S_grid1, T_grid1 = np.meshgrid(S_axis,T_axis)
    Greek1 = lambda s,t: BS_Greeks(s,K,sigma,r,t, option_type)[greek_name]
    label = "Underlying prices"
    
    r_grid2, T_grid2 = np.meshgrid(r_axis,T_axis)
    Greek2 = lambda l,t: BS_Greeks(S,K,sigma,l,t, option_type)[greek_name]
    if greek_name!= 'rho':
        Greek = Greek1
        X_grid = S_grid1
        label = "Underlying prices"
        Y_grid = T_grid1
        
    else:
        Greek = Greek2
        label = "Risk-free rate"
        X_grid = r_grid2
        Y_grid = T_grid2
       
    greek_grid = np.vectorize(Greek)(X_grid, Y_grid)
    
    fig, ax = plt.subplots()
    c = ax.contourf(X_grid, Y_grid*365, greek_grid,
                       levels = 50, cmap = 'viridis')
    fig.colorbar(c, ax=ax)
    ax.set_xlabel(label)
    ax.set_ylabel("Time to maturity")
    ax.set_title(f'Sensitivity of {greek_name}')
    st.pyplot(fig)
    return None

# First seperate columns for parameters and charts

col_params, col_charts = st.columns([1,3])

with col_params:
    st.header("Parameters")
    # Then create sliders for the inputs of the model
    S = st.slider("Underlying market price",10,300,100)
    K = st.slider("Strike price", 10, 300, 100)
    T = st.slider("Time to maturity", 1,730,180)/365
    r = st.slider("Risk-free rate", 0.0, 0.5, 0.01)
    sigma = st.slider("Volatility", 0.01,1.0,0.1)
    
    # Also initiate radio buttons to switch between option types
    option_type = st.radio("Option type", ['call','put'])
    
    # Get the Black-Scholes option prices
    price = BS_Price(S,K,sigma,r,T,option_type)
    st.write(f" Prix de l'option {option_type.upper()} : {price:2f} €")

with col_charts:
    '''
    This sections enables visualisation of option price fluctuations with 
    respect to each parameter under Black-Scholes. Feel free to adjust 
    parameters to your liking.
    '''
    st.header("Visualisation")
    cols = st.columns(2)                # columns for charts

    # Graph 1: Option price vs Underlying price
    S_axis = np.linspace(10, 300, 1000)
    prices_S = [BS_Price(s,K,T,r,sigma,option_type) for s in S_axis]
    fig1,ax1 = plt.subplots()
    ax1.plot(S_axis, prices_S)
    ax1.set_xlabel("Underlying price")
    ax1.set_ylabel("Option price")
    ax1.set_title("Option price vs Underlying price")
    cols[0].pyplot(fig1)

    # Graph 2: Option price vs Volatility
    sigma_axis = np.linspace(0.01,1.0,100)
    prices_sigma = [BS_Price(S,K,T,r,s,option_type) for s in sigma_axis]
    fig2,ax2 = plt.subplots()
    ax2.plot(sigma_axis,prices_sigma)
    ax2.set_xlabel("Volatility")
    ax2.set_ylabel("Option price")
    ax2.set_title("Option price vs Volatility")
    cols[1].pyplot(fig2)

    # Graph 3: Option price vs Time to Maturity
    T_axis = np.linspace(1/365,2,100)
    prices_T = [BS_Price(S,K,tau,r,sigma,option_type) for tau in T_axis]
    fig3,ax3 = plt.subplots()
    ax3.plot(T_axis*365, prices_T)
    ax3.set_xlabel("Time to Maturity")
    ax3.set_ylabel("Option price")
    ax3.set_title("OPtion price vs Time to Maturity")
    cols[0].pyplot(fig3)

    # Graph 4: Option price vs risk-free rate
    r_axis = np.linspace(0,0.5,500)
    prices_r = [BS_Price(S,K,T,f,sigma,option_type) for f in r_axis]
    fig4,ax4 = plt.subplots()
    ax4.plot(r_axis,prices_r)
    ax4.set_xlabel("Risk-free rate")
    ax4.set_ylabel("Option price")
    ax4.set_title("Option price vs Risk-free rate")
    cols[1].pyplot(fig4)
 
# ------------------------------------------------------------------------------
'''
Here we display heatmaps to make sense of greek sensitivies to market price and
time to maturity, except for rho, which only makes sense for >1 year maturity.
For rho, we replace market price with the model's risk-free rate.
'''
# ------------------------------------------------------------------------------
st.header("Greek sensitivities")

Maturity = st.radio("Maturity (days)", [30,90,180,365,730])

# Give user the possibility to choose which Greeks to showcase
greeks_to_plot = st.multiselect('Affichage des grecques',
                            options = ['Delta','Gamma','Vega','Theta','rho'],
                            default=['Delta']
                                )

# Finally plot the selected greeks in 2 columns

for i in range(0,len(greeks_to_plot),2):
    cols = st.columns(2)
    for j,greek in enumerate(greeks_to_plot[i:i+2]):
        with cols[j]:
            greeks_heatmaps(greek, S, K, sigma, r, option_type,Maturity)
