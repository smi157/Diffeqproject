import numpy as np
from scipy.optimize import minimize

# Data, it is normalized by dividing by thousand
hare_data = np.array([21, 12, 24, 50, 80, 80, 90, 69, 80, 93, 72, 27, 14, 16, 38, 50, 153, 145, 106, 46, 23, 2, 4, 8, 7, 60, 46, 50, 103, 87, 68, 17, 10, 17, 16, 15, 46, 55, 137, 137, 95, 37, 22, 50, 54, 65, 60, 81, 95, 56, 18, 5, 2, 15, 2, 6, 45])

lynx_data = np.array([49, 21, 9, 7, 5, 5, 11, 22, 33, 33, 27, 18, 8, 4, 4, 4, 20, 35, 68, 70, 40, 22, 9, 5, 4, 10, 18, 19, 43, 37, 22, 15, 10, 8, 8, 30, 52, 75, 80, 33, 20, 13, 7, 6, 10, 20, 35, 55, 40, 28, 16, 5, 6, 10, 21, 35, 50])

years = np.arange(1847, 1904)  # 57 years



def diffeqproject(params, years, H0, L0, dt=0.01):
    alpha, beta, gamma, delta = params
    
    # Number of Euler steps between each year
    steps_per_year = int(1/dt)
    total_steps = len(years) * steps_per_year
    
    H = np.zeros(total_steps + 1)
    L = np.zeros(total_steps + 1)
    H[0] = H0
    L[0] = L0
    
    # Euler integration
    for i in range(total_steps):


        dH = (alpha * H[i] - beta * H[i] * L[i]) * dt
        dL = (-gamma * L[i] + delta * H[i] * L[i]) * dt
        
        H_new = H[i] + dH
        L_new = L[i] + dL
        
        
        H[i+1] = H_new
        L[i+1] = L_new
         
    
    H_pred = H[::steps_per_year][1:len(years)+1]
    L_pred = L[::steps_per_year][1:len(years)+1]
    
    return H_pred, L_pred

def objective(params, years, H_data, L_data):
    # sum of squared errors

    alpha, beta, gamma, delta = params
    
    H_pred, L_pred = diffeqproject(params, years, H_data[0], L_data[0], dt=0.01)
    
    
    sse = np.sum((H_data - H_pred)**2 + (L_data - L_pred)**2)

        
    return sse


first_guess = [0.5, 0.02, 0.5, 0.02]


result = minimize(objective, initial_guesses,
                  args=(years, hare_data, lynx_data),
                  method='Nelder-Mead')

alpha, beta, gamma, delta = result.x

print(f"Fitted parameters:")
print(f"α = {alpha:.4f}")
print(f"β = {beta:.4f}")
print(f"γ = {gamma:.4f}")
print(f"δ = {delta:.4f}")