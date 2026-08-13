% ============================================================
% DIFFUSE OPTICAL TOMOGRAPHY (DOT) - MINIMAL & STABLE
% Forward & Inverse using Diffusion Equation
% ============================================================

clc; clear; close all;

%% ============================================================
% 1. INPUT PARAMETERS
% ============================================================

Nx = 50;                    % Grid points
Ny = 50;
L  = 1.0;                   % Domain size
dx = L/Nx;

mu_a_bg  = 0.01;            % Background absorption
mu_a_obj = 0.05;            % Object absorption
mu_sp    = 1.0;             % Reduced scattering
D        = 1/(3*mu_sp);     % Diffusion coefficient

num_sources   = 8;          % Number of sources
num_iter      = 25;         % Inverse iterations
step_size     = 0.001;      % Gradient descent step

%% ============================================================
% 2. DOMAIN & TRUE OBJECT
% ============================================================

[x,y] = meshgrid(linspace(-0.5,0.5,Nx));

r = sqrt(x.^2 + y.^2);
mu_a_true = mu_a_bg * ones(Nx,Ny);
mu_a_true(r < 0.15) = mu_a_obj;

figure;
imagesc(mu_a_true); axis image;
title('True Absorption Map');
colorbar;

%% ============================================================
% 3. MULTIPLE LIGHT SOURCES
% ============================================================

theta = linspace(0,2*pi,num_sources+1);
theta(end) = [];

sources = zeros(Nx,Ny,num_sources);

for k = 1:num_sources
    sx = round(Nx/2 + (Nx/2-3)*cos(theta(k)));
    sy = round(Ny/2 + (Ny/2-3)*sin(theta(k)));
    sources(sx,sy,k) = 1/dx^2;
end

%% ============================================================
% 4. DETECTORS (BOUNDARY)
% ============================================================

detectors = false(Nx,Ny);
detectors([1 end],:) = true;
detectors(:,[1 end]) = true;

%% ============================================================
% 5. FORWARD PROBLEM (MEASUREMENTS)
% ============================================================

Measured = [];

for k = 1:num_sources
    Phi = forward_diffusion(mu_a_true, D, sources(:,:,k), dx);
    Measured = [Measured; Phi(detectors)];
end

%% ============================================================
% 6. INVERSE PROBLEM (RECONSTRUCTION)
% ============================================================

mu_a_rec = mu_a_bg * ones(Nx,Ny);   % Initial guess

for it = 1:num_iter
    
    Predicted = [];
    gradient  = zeros(Nx,Ny);
    
    for k = 1:num_sources
        
        Phi = forward_diffusion(mu_a_rec, D, sources(:,:,k), dx);
        Predicted = [Predicted; Phi(detectors)];
        
        % Sensitivity (adjoint-inspired, stable)
        gradient = gradient + Phi.^2;
    end
    
    residual = Predicted - Measured;
    
    % Normalize gradient for stability
    gradient = gradient / max(gradient(:));
    
    % Gradient descent update (CORRECT SIGN)
    mu_a_rec = mu_a_rec - step_size * gradient * mean(residual);
    
    % Physical constraint
    mu_a_rec(mu_a_rec < 0) = mu_a_bg;
    
    fprintf('Iteration %d | Error = %.6f\n', it, norm(residual));
end

%% ============================================================
% 7. RESULT
% ============================================================

figure;
imagesc(mu_a_rec); axis image;
title('Reconstructed Absorption Map (DOT)');
colorbar;

%% ============================================================
% 8. FORWARD SOLVER FUNCTION
% ============================================================
function Phi = forward_diffusion(mu_a, D, S, dx)
% Solves:
%  -div(D grad(Phi)) + mu_a * Phi = S

    [Nx,Ny] = size(mu_a);
    N = Nx * Ny;
    
    e = ones(N,1);
    
    % 2D Laplacian (5-point stencil)
    L = spdiags([-e -e 4*e -e -e], ...
        [-Nx -1 0 1 Nx], N, N);
    
    A = (D/dx^2)*L + spdiags(mu_a(:),0,N,N);
    
    Phi = A \ S(:);
    Phi = reshape(Phi,Nx,Ny);
end
