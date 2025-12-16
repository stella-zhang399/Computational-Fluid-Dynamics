#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 20:38:48 2025

@author: zml
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.linalg import gmres, bicgstab
from scipy.integrate import solve_ivp
from scipy.sparse import spdiags
import time

#%% Part (a)

# Direct method, solve Ax=b
m = 64
n = m**2
L = 10

dx = (2.0 * L) / m
dy = (2.0 * L) / m

# Construct matrix A
e0 = np.zeros((n, 1))
e1 = np.ones((n, 1))
e2 = np.copy(e1)
e4 = np.copy(e0)

for j in range(1, m+1):
    e2[m*j-1] = 0
    e4[m*j-1] = 1
    
e3 = np.zeros_like(e2)
e3[1:n] = e2[0:n-1]
e3[0] = e2[n-1]

e5 = np.zeros_like(e4)
e5[1:n] = e4[0:n-1]
e5[0] = e4[n-1]

diagonal_a = [e1.flatten(), e1.flatten(), e5.flatten(), e2.flatten(),
              -4 * e1.flatten(), e3.flatten(), e4.flatten(), e1.flatten(), 
              e1.flatten()]

offsets_a = [-(n-m), -m, -m+1, -1, 0, 1, m-1, m, (n-m)]

A = (1 / (dx**2)) * spdiags(diagonal_a, offsets_a, n, n).toarray()
A[0, 0] =  2 / (dx**2)

# Construct matrix B
diagonal_b = [e1.flatten(), -1 * e1.flatten(), e1.flatten(), -1 * e1.flatten(),]
offsets_b = [-(n-m), -m, m, (n-m)]

B = (1 / (2 * dx)) * spdiags(diagonal_b, offsets_b, n, n).toarray()

# Construct matrix C
e0 = np.zeros((n, 1))
e1 = np.ones((n, 1))
e2 = np.copy(e0)
e4 = np.copy(e1)

for j in range(1, m+1):
    e2[m*j-1] = 1
    e4[m*j-1] = 0
    
e3 = np.zeros_like(e2)
e3[1:n] = e2[0:n-1]
e3[0] = e2[n-1]

e5 = np.zeros_like(e4)
e5[1:n] = e4[0:n-1]
e5[0] = e4[n-1]

diagonal_c = [e3.flatten(), -1 * e4.flatten(), e5.flatten(), -1 * e2.flatten()]
offsets_c = [-m+1, -1, 1, m-1]

C = (1 / (2 * dx)) * spdiags(diagonal_c, offsets_c, n, n).toarray()

# Parameters
nu = 0.001
t_span = [0.0, 4.0]
t_eval = np.arange(0.0, 4.0 + 0.5, 0.5)

# Initial conditions
x1 = np.linspace(-L, L, m+1)
y1 = np.linspace(-L, L, m+1)
x = x1[:m]
y = y1[:m]
X, Y = np.meshgrid(x, y)
omega_init_grid = np.exp(-X**2 - (Y**2 / 20.0))
omega_init_vec = omega_init_grid.reshape(n, order='F')

# Time tracking
start_time_direct = time.time()

def rhs_direct(t, omega_init_vec):
    psi_direct = spla.spsolve(A, omega_init_vec)
    rhs = nu * np.dot(A, omega_init_vec) - np.dot(B, psi_direct) * np.dot(C, omega_init_vec) + np.dot(B, omega_init_vec) * np.dot(C, psi_direct)
    return rhs

solution_direct = solve_ivp(
    fun=rhs_direct, 
    t_span=t_span, 
    y0=omega_init_vec, 
    t_eval=t_eval, 
    method='RK45'
)

A1 = solution_direct.y.T

end_time_direct = time.time()
time_direct = end_time_direct - start_time_direct

# LU decomposition
start_time_lu = time.time()

def rhs_lu(t, omega_init_vec):
    A_lu = spla.splu(A)
    psi_lu = A_lu.solve(omega_init_vec)
    rhs = nu * np.dot(A, omega_init_vec) - np.dot(B, psi_lu) * np.dot(C, omega_init_vec) + np.dot(B, omega_init_vec) * np.dot(C, psi_lu)
    return rhs

solution_lu = solve_ivp(
    fun=rhs_lu, 
    t_span=t_span, 
    y0=omega_init_vec, 
    t_eval=t_eval, 
    method='RK45'
)

A2 = solution_lu.y.T

end_time_lu = time.time()
time_lu = end_time_lu - start_time_lu

#%% Part (b)

# bicgstab
start_time_bicgstab = time.time()

def rhs_bicgstab(t, omega_init_vec):
    psi_bicgstab, info_bicgstab = bicgstab(A, omega_init_vec, rtol=1e-5)
    rhs = nu * np.dot(A, omega_init_vec) - np.dot(B, psi_bicgstab) * np.dot(C, omega_init_vec) + np.dot(B, omega_init_vec) * np.dot(C, psi_bicgstab)
    return rhs

solution_bicgstab = solve_ivp(
    fun=rhs_bicgstab, 
    t_span=t_span, 
    y0=omega_init_vec, 
    t_eval=t_eval, 
    method='RK45'
)

A3 = solution_bicgstab.y.T

end_time_bicgstab = time.time()
time_bicgstab = end_time_bicgstab - start_time_bicgstab

# gmres
start_time_gmres = time.time()

def rhs_gmres(t, omega_init_vec):
    psi_gmres, info_gmres = gmres(A, omega_init_vec, rtol=1e-5, restart=50, maxiter=200)
    rhs = nu * np.dot(A, omega_init_vec) - np.dot(B, psi_gmres) * np.dot(C, omega_init_vec) + np.dot(B, omega_init_vec) * np.dot(C, psi_gmres)
    return rhs

solution_gmres = solve_ivp(
    fun=rhs_gmres, 
    t_span=t_span, 
    y0=omega_init_vec, 
    t_eval=t_eval, 
    method='RK45'
)

A4 = solution_gmres.y.T

end_time_gmres = time.time()
time_gmres = end_time_gmres - start_time_gmres

#%% Part (c)

# FFT
kx = ((2 * np.pi) / (2 * L)) * np.concatenate((np.arange(0, m/2), np.arange(-m/2, 0)))
ky = ((2 * np.pi) / (2 * L)) * np.concatenate((np.arange(0, m/2), np.arange(-m/2, 0)))
kx[0] = 1e-6
ky[0] = 1e-6

KX, KY = np.meshgrid(kx, ky)
K = KX**2 + KY**2

start_time_fft = time.time()

def rhs_fft(t, omega_init_vec):
    omega_grid = omega_init_vec.reshape((m, m), order='F')
    omega_hat = np.fft.fft2(omega_grid)
    psi_hat = -omega_hat / K
    psi_fft = np.real(np.fft.ifft2(psi_hat)).reshape(n, order='F')
    rhs = nu * np.dot(A, omega_init_vec) - np.dot(B, psi_fft) * np.dot(C, omega_init_vec) + np.dot(B, omega_init_vec) * np.dot(C, psi_fft)
    return rhs

solution_fft = solve_ivp(
    fun=rhs_fft, 
    t_span=t_span, 
    y0=omega_init_vec, 
    t_eval=t_eval, 
    method='RK45'
)

A5 = solution_fft.y.T

end_time_fft = time.time()
time_fft = end_time_fft - start_time_fft






















