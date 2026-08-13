%% compute_metrics.m
% Computes and prints reconstruction performance metrics.
%
% Paper Section 4.4 & Table 1:
%   MSE     = mean{ [μa_true(i) - μa_est(i)]^2 }
%   nRMSE   = sqrt(MSE) / (μa_max - μa_min)
%   OCE     = |centroid_est - centroid_true|  (mm)
%   Co      = 20*log10( Δμa_I / Δμa_B )  (expressed as % of actual)

function compute_metrics(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh, cfg)

    mu_a_true = phantom.mu_a_true;

    fprintf('\n── Performance Metrics ─────────────────────────────\n');
    labels = {'LSQ only','LSQ+GA','LSQ+GA+Filter'};
    maps   = {mu_a_lsq, mu_a_ga, mu_a_final};

    for k = 1:3
        mu_e = maps{k};
        MSE    = mean((mu_a_true - mu_e).^2);
        nRMSE  = sqrt(MSE) / (max(mu_e) - min(mu_e) + 1e-15);

        % Inclusion mask: pixels > 50% of max true absorption
        thresh  = 0.50 * max(mu_a_true);
        inc_mask = mu_a_true > thresh;
        bg_mask  = ~inc_mask;

        % Centroid of estimated inclusion region
        inc_est_mask = mu_e > 0.50 * max(mu_e);
        cx_e = mean(mesh.nodes(mesh.tri,1), 2);
        cy_e = mean(mesh.nodes(mesh.tri,2), 2);

        if any(inc_est_mask)
            w     = mu_e(inc_est_mask);
            cx_est = sum(w .* cx_e(inc_est_mask)) / sum(w);
            cy_est = sum(w .* cy_e(inc_est_mask)) / sum(w);
        else
            cx_est = 0; cy_est = 0;
        end
        if any(inc_mask)
            w_t    = mu_a_true(inc_mask);
            cx_true = sum(w_t .* cx_e(inc_mask)) / sum(w_t);
            cy_true = sum(w_t .* cy_e(inc_mask)) / sum(w_t);
        else
            cx_true = 0; cy_true = 0;
        end
        OCE = sqrt((cx_est - cx_true)^2 + (cy_est - cy_true)^2);

        % Observed contrast (paper Eq. defined in Section 4.4)
        delta_I = mean(mu_e(inc_mask))  - mean(mu_e(bg_mask));
        delta_B = mean(mu_e(bg_mask));
        if delta_B > 0 && delta_I > 0
            Co_dB  = 20 * log10(delta_I / delta_B);
            % Actual contrast (from true map)
            delta_I_true = mean(mu_a_true(inc_mask)) - mean(mu_a_true(bg_mask));
            delta_B_true = mean(mu_a_true(bg_mask));
            Co_true_dB   = 20 * log10(delta_I_true / delta_B_true);
            Co_pct       = 100 * Co_dB / (abs(Co_true_dB) + 1e-15);
        else
            Co_pct = 0;
        end

        fprintf('  %-20s  MSE=%.4e  nRMSE=%.4f  OCE=%.3f mm  Co=%.1f%%\n', ...
                labels{k}, MSE, nRMSE, OCE, Co_pct);
    end
    fprintf('──────────────────────────────────────────────────\n\n');
end
