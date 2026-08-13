%% generate_measurements.m
% Generates the synthetic boundary intensity measurements by solving the
% forward problem on the TRUE absorption map (paper Section 4.1).
%
% OUTPUT
%   M_measured  [nDet x nSrc]   log-intensity at detectors for each source

function M_measured = generate_measurements(mesh, phantom, cfg)

    nSrc      = cfg.nSrc;
    nDet      = cfg.nDet;
    mu_a_true = phantom.mu_a_true;
    mu_sp     = phantom.mu_sp;

    M_measured = zeros(nDet, nSrc);
    for s = 1:nSrc
        src_pos = mesh.src(s,:);
        [~, det_I] = forward_cw_dot(mesh, mu_a_true, mu_sp, src_pos, cfg);
        M_measured(:,s) = log(det_I);   % work in log-intensity (common DOT)
    end

    fprintf('   Measurements generated: %d sources × %d detectors\n', nSrc, nDet);
end
