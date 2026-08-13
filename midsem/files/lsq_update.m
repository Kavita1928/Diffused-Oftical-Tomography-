%% lsq_update.m
% Performs ONE Tikhonov-regularised least-squares update.
%
% Paper Eq.(4):
%   [J^T J + λI] Δμ = J^T ΔM
%
% INPUTS
%   J       – [nMeas x nElem]
%   dM      – [nMeas x 1]     residual (measured − predicted)
%   lambda  – regularisation parameter (paper: 6e-6)
% OUTPUT
%   dmu_a   – [nElem x 1]    update vector

function dmu_a = lsq_update(J, dM, lambda)
    A      = J' * J + lambda * eye(size(J,2));
    b      = J' * dM;
    dmu_a  = A \ b;
end
