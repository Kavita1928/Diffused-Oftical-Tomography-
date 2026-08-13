%% lsq_reconstruction.m
% Iterative model-based least-squares reconstruction (paper Section 2.2.1).
%
% Iterates:
%   1. Solve forward for current μa → M_pred
%   2. Compute residual ΔM = M_measured − M_pred
%   3. Build Jacobian J
%   4. Update μa += [J^T J + λI]^{-1} J^T ΔM
%   5. Clamp μa to physical bounds
%
% INPUTS
%   mesh       – mesh struct
%   M_measured – [nDet x nSrc]  log-intensity measurements
%   cfg        – config struct
% OUTPUT
%   mu_a       – [nElem x 1]  reconstructed absorption after LSQ

function mu_a = lsq_reconstruction(mesh, M_measured, cfg)

    nElem    = mesh.nElem;
    mu_sp    = cfg.bg_mu_sp * ones(nElem, 1);
    lambda   = cfg.lambda;
    maxIter  = cfg.lsq_maxIter;
    tol      = cfg.lsq_tol;
    nSrc     = cfg.nSrc;
    nDet     = cfg.nDet;

    % Initial guess: uniform background (paper: "initial guess values are
    % chosen randomly within the limit" – we use background for stability)
    mu_a = cfg.bg_mu_a * ones(nElem, 1);

    M_meas_vec = M_measured(:);   % [nDet*nSrc x 1]

    prev_cost = Inf;
    for iter = 1:maxIter
        % ── Forward solve at all sources ──────────────────────────────
        M_pred = zeros(nDet, nSrc);
        for s = 1:nSrc
            [~, det_I] = forward_cw_dot(mesh, mu_a, mu_sp, mesh.src(s,:), cfg);
            M_pred(:,s) = log(det_I);
        end

        dM   = M_meas_vec - M_pred(:);   % residual
        cost = norm(dM)^2;

        fprintf('   LSQ iter %2d/%2d  ||ΔM|| = %.4e\n', iter, maxIter, sqrt(cost));

        if abs(prev_cost - cost) / (abs(prev_cost)+1e-15) < tol
            fprintf('   Converged at iteration %d\n', iter);
            break;
        end
        prev_cost = cost;

        % ── Jacobian ──────────────────────────────────────────────────
        J = compute_jacobian(mesh, mu_a, mu_sp, M_pred, cfg);

        % ── Update ───────────────────────────────────────────────────
        dmu_a = lsq_update(J, dM, lambda);
        mu_a  = mu_a + dmu_a;

        % Clamp to physical range [background, upper_GA_bound]
        mu_a = max(mu_a, cfg.bg_mu_a * 0.1);
        mu_a = min(mu_a, cfg.ga.upperMuA);
    end

    fprintf('   LSQ done. μa range [%.4f, %.4f] mm^-1\n', min(mu_a), max(mu_a));
end
