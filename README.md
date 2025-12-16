# Computational-Fluid-Dynamics
2D fluid dynamics simulation and numerical optimization project. Models vorticity transport (PDEs) and benchmarks performance of Direct, Iterative, and Spectral (FFT) linear solvers for high-performance scientific computing.

## Project Overview & Objective
This project simulates the time-evolution of two-dimensional incompressible fluid flow using the Vorticity-Streamfunction formulation. The core objective was not only to accurately model the dynamics (e.g., vortex mergers) but also to perform computational performance benchmarking on the critical sub-problem: solving the sparse linear system derived from the Streamfunction equation ($\nabla^2\psi = \omega$). The central challenge addressed was the optimization of linear system solvers to reduce computational cost, comparing conventional methods against highly efficient spectral methods.

## Methodology & Implementation
The governing equations were discretized using finite difference methods, transforming the problem into a system of large, sparse linear equations. The simulation involved time-stepping the vorticity equation and solving the resulting linear system for the streamfunction ($\psi$) at each step.Three distinct classes of numerical solvers were implemented and benchmarked for the $\nabla^2\psi=\omega$ system:

* Direct Methods: Solved using backslash command (scipy.sparse.linalg.spsolve) and sparse LU Decomposition (scipy.sparse.linalg.splu) to establish a baseline for total execution time and memory usage.
   
* Iterative Methods: Employed standard techniques like BiCGSTAB and GMRES (scipy.sparse.linalg.bicgstab, scipy.sparse.linalg.gmres). Performance was tuned by tracking residual errors and iteration counts.

* Spectral Methods (FFT): Implemented a high-order numerical solution using the Fast Fourier Transform, exploiting the periodic boundary conditions to solve the system entirely in the frequency domain.

## Key Findings & Performance Analysis

* Computational Optimization: Quantitative benchmarking confirmed the FFT-based Spectral Method achieved the fastest solution time and lowest operational complexity, resulting in superior performance compared to both Direct (Backslash & LU) and Iterative (GMRES/BiCGSTAB) solvers.

* System Modeling: Successfully modeled the time-dependent evolution of vorticity, simulating complex dynamic scenarios such as the collision and merger of oppositely-charged Gaussian vortices.

* Data Integrity: All models utilized sparse matrix structures (scipy.sparse) to efficiently manage large grid data ($N=64\times 64$ grid points) and minimize memory footprint.
