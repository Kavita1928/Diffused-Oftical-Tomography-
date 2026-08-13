function run_reconstruction(phantomID)

    if nargin < 1
        phantomID = 'P2';
    end

    clc;

    fprintf('\n========================================\n');
    fprintf(' CW-DOT Hybrid Reconstruction\n');
    fprintf(' Phantom: %s\n', phantomID);
    fprintf('========================================\n\n');

    %% ── 1. Configuration ─────────────────────────────────────────────
    cfg = get_config(phantomID);

    %% ── 2. Build phantom & mesh ──────────────────────────────────────
    fprintf('[1/6] Building phantom and FEM mesh...\n');
    phantom = build_phantom(cfg);
    mesh    = generate_mesh(cfg);

    %% ── 3. Forward → measurements ────────────────────────────────────
    fprintf('[2/6] Generating measurement data...\n');
    M_measured = generate_measurements(mesh, phantom, cfg);

    %% ── 4. Least-squares reconstruction ──────────────────────────────
    fprintf('[3/6] LSQ reconstruction...\n');
    mu_a_lsq = lsq_reconstruction(mesh, M_measured, cfg);

    %% ── 5. GA refinement ─────────────────────────────────────────────
    fprintf('[4/6] GA refinement...\n');
    mu_a_ga = ga_refine_mu_a(mesh, M_measured, mu_a_lsq, cfg);

    %% ── 6. Filtering ─────────────────────────────────────────────────
    fprintf('[5/6] Alpha-trimmed filter...\n');
    mu_a_final = alpha_trim_filter(mesh, mu_a_ga, cfg);

    %% ── 7. Metrics ───────────────────────────────────────────────────
    fprintf('[6/6] Metrics...\n');
    compute_metrics(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh, cfg);

    %% ── Save & plot ─────────────────────────────────────────────────
    if ~exist('results','dir'), mkdir('results'); end

    save(sprintf('results/recon_%s.mat', phantomID), ...
        'phantom','mesh','mu_a_lsq','mu_a_ga','mu_a_final','cfg');

    plot_results(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh, cfg, phantomID);

    fprintf('\nDone.\n');
end

% ═══════════════════════════════════════════════════════════════
function cfg = get_config(phantomID)

    % Shared parameters
    cfg.lambda = 6e-6;
    cfg.lsq_maxIter = 20;
    cfg.lsq_tol = 1e-6;

    cfg.ga.popSize = 40;
    cfg.ga.maxGen = 50;
    cfg.ga.migrateAfterGen = 25;
    cfg.ga.migrateFrac = 0.80;
    cfg.ga.fitTol = 1e-5;
    cfg.ga.upperMuA = 0.8;
    cfg.ga.refineTopPct = 0.10;

    cfg.filter.maskSize = 5;
    cfg.filter.alpha = 20;

    cfg.A_hat = 2.737;

    switch upper(phantomID)

        case 'P2'
            cfg.domainR = 80;
            cfg.nSrc = 16; cfg.nDet = 16;
            cfg.bg_mu_a = 0.025;
            cfg.bg_mu_sp = 2.0;

            cfg.inclusions = struct( ...
                'shape', {{'circle'}}, ...
                'cx', [20], 'cy', [-20], ...
                'r', [20], ...
                'mu_a', [0.2]);

        case 'P3'
            cfg.domainR = 80;
            cfg.nSrc = 16; cfg.nDet = 16;
            cfg.bg_mu_a = 0.025;
            cfg.bg_mu_sp = 2.0;

            cfg.inclusions = struct( ...
                'shape', {{'circle','ellipse'}}, ...
                'cx', [-25, 28], 'cy', [-25, 28], ...
                'r', [12.5, 20], ...
                'r2', [12.5, 12.5], ...
                'mu_a', [0.2, 0.2]);

        case 'P4'
            cfg.domainR = 80;
            cfg.nSrc = 16; cfg.nDet = 16;
            cfg.bg_mu_a = 0.025;
            cfg.bg_mu_sp = 2.0;

            cfg.inclusions = struct( ...
                'shape', {{'circle','circle'}}, ...
                'cx', [22, -28], 'cy', [-22, 34], ...
                'r', [15, 15], ...
                'mu_a', [0.2, 0.3]);

        case 'EXP'
            cfg.domainR = 25;
            cfg.nSrc = 7; cfg.nDet = 7;
            cfg.bg_mu_a = 0.056;
            cfg.bg_mu_sp = 5.0;

            cfg.inclusions = struct( ...
                'shape', {{'circle','circle'}}, ...
                'cx', [0, 6], 'cy', [10, -10], ...
                'r', [4, 3.5], ...
                'mu_a', [0.52, 0.52]);

        otherwise
            error('Unknown phantomID');
    end
end
