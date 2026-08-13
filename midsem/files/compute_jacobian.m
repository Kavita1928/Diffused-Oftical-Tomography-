%% compute_jacobian.m
% Computes the Jacobian J = ∂M/∂μa by finite-difference perturbation.
%
% Paper Section 2.2.1:
%   "the Jacobian has been computed using the perturbation method"
%   J(d,s,e) = [M(μa+δ) - M(μa)] / δ   for each element e
%
% The full Jacobian is [nDet*nSrc x nElem].
%
% INPUTS
%   mesh    – mesh struct
%   mu_a    – [nElem x 1] current absorption estimate
%   mu_sp   – [nElem x 1] scattering (constant)
%   M0      – [nDet  x nSrc] log-intensity at current mu_a (pre-computed)
%   cfg     – config struct
% OUTPUT
%   J       – [nMeas x nElem]  Jacobian matrix

function J = compute_jacobian(mesh, mu_a, mu_sp, M0, cfg)

    nElem = mesh.nElem;
    nSrc  = cfg.nSrc;
    nDet  = cfg.nDet;
    nMeas = nDet * nSrc;

    delta = 1e-5 * max(mu_a);   % perturbation step
    delta = max(delta, 1e-7);

    J = zeros(nMeas, nElem);

    for e = 1:nElem
        mu_a_pert     = mu_a;
        mu_a_pert(e)  = mu_a(e) + delta;

        M_pert = zeros(nDet, nSrc);
        for s = 1:nSrc
            [~, det_I] = forward_cw_dot(mesh, mu_a_pert, mu_sp, mesh.src(s,:), cfg);
            M_pert(:,s) = log(det_I);
        end

        dM          = (M_pert - M0) / delta;   % [nDet x nSrc]
        J(:, e)     = dM(:);                   % column vectorise
    end
end
