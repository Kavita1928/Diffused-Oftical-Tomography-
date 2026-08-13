%% ga_refine_mu_a.m
% Refines absorption coefficients in the high-absorption region using GA.
%
% Paper Section 2.2.2:
%   "reconstructed absorption coefficient values which are greater than
%    50% of the maximum values or the top 30% coefficient values,
%    whichever is maximum, are considered for further refinement"
%   Fitness: θ = ||Ma − f(x')||²  (L2 between measured and predicted)
%   Population size: 150
%   Max iterations: 500
%   Fitness tolerance: 0.00001
%   Migration: after 25 generations, 80% of old population migrates
%   Upper bound: 0.8 mm^-1
%
% INPUTS
%   mesh       – mesh struct
%   M_measured – [nDet x nSrc]  log-intensity measurements
%   mu_a_init  – [nElem x 1]   LSQ result used as initial condition
%   cfg        – config struct
% OUTPUT
%   mu_a_out   – [nElem x 1]   GA-refined absorption map

function mu_a_out = ga_refine_mu_a(mesh, M_measured, mu_a_init, cfg)

    nElem   = mesh.nElem;
    mu_sp   = cfg.bg_mu_sp * ones(nElem, 1);
    nSrc    = cfg.nSrc;
    nDet    = cfg.nDet;

    mu_a_out = mu_a_init;   % start from LSQ result

    % ── Select elements for refinement ──────────────────────────────────
    % Paper: >50% of max μa OR top 30%, whichever gives more elements
    thresh_50pct = 0.50 * max(mu_a_init);
    mask_50pct   = mu_a_init > thresh_50pct;

    [~, sort_idx]  = sort(mu_a_init, 'descend');
    n_top30        = max(1, round(cfg.ga.refineTopPct * nElem));
    mask_top30     = false(nElem,1);
    mask_top30(sort_idx(1:n_top30)) = true;

    refine_mask = mask_50pct | mask_top30;   % union → "whichever is larger"
    refine_idx  = find(refine_mask);
    nVar        = numel(refine_idx);

    fprintf('   GA refining %d / %d elements (%.1f%%)\n', ...
            nVar, nElem, 100*nVar/nElem);

    if nVar == 0
        return
    end

    % ── GA parameter bounds ──────────────────────────────────────────────
    lb = min(mu_a_init(refine_idx));   % lower bound = min reconstructed
    ub = cfg.ga.upperMuA;              % 0.8 mm^-1

    % ── Run custom GA ────────────────────────────────────────────────────
    popSize      = cfg.ga.popSize;      % 150
    maxGen       = cfg.ga.maxGen;       % 500
    migrAfterGen = cfg.ga.migrateAfterGen; % 25
    migrateFrac  = cfg.ga.migrateFrac;  % 0.80
    fitTol       = cfg.ga.fitTol;       % 1e-5
    M_meas_vec   = M_measured(:);

    % Initialise population from LSQ result + random perturbation
    rng(0,'twister');
    pop = repmat(mu_a_init(refine_idx)', popSize, 1);   % [popSize x nVar]
    noise_scale = 0.1 * (ub - lb);
    pop = pop + noise_scale * randn(popSize, nVar);
    pop = max(lb, min(ub, pop));

    % Evaluate initial fitness
    fit = evaluate_population(pop, refine_idx, mu_a_out, mu_sp, mesh, cfg, M_meas_vec);

    best_fit   = min(fit);
    best_chrom = pop(fit == best_fit, :);
    best_chrom = best_chrom(1,:);

    prev_best = Inf;
    stall_count = 0;

    for gen = 1:maxGen
        % ── Selection (tournament, size 3) ──────────────────────────
        new_pop = zeros(size(pop));
        for i = 1:popSize
            cands = randperm(popSize, 3);
            [~, wi] = min(fit(cands));
            new_pop(i,:) = pop(cands(wi),:);
        end

        % ── Crossover (single-point, Pc=0.8) ────────────────────────
        Pc = 0.8;
        for i = 1:2:popSize-1
            if rand < Pc
                pt  = randi(nVar-1);
                tmp = new_pop(i, pt+1:end);
                new_pop(i,   pt+1:end) = new_pop(i+1, pt+1:end);
                new_pop(i+1, pt+1:end) = tmp;
            end
        end

        % ── Mutation (Gaussian, Pm=0.02) ─────────────────────────────
        Pm   = 0.02;
        mask = rand(size(new_pop)) < Pm;
        new_pop(mask) = new_pop(mask) + 0.02*(ub-lb)*randn(sum(mask(:)),1);
        new_pop = max(lb, min(ub, new_pop));

        % ── Migration (every migrAfterGen generations) ───────────────
        % "80% of old population will migrate to the new population"
        if mod(gen, migrAfterGen) == 0
            n_migrate = round(migrateFrac * popSize);
            [~, worst_idx] = sort(fit, 'descend');
            [~, best_idx]  = sort(fit, 'ascend');
            new_pop(worst_idx(1:n_migrate), :) = ...
                pop(best_idx(1:n_migrate), :);
        end

        pop = new_pop;
        fit = evaluate_population(pop, refine_idx, mu_a_out, mu_sp, mesh, cfg, M_meas_vec);

        [cur_best, bi] = min(fit);
        if cur_best < best_fit
            best_fit   = cur_best;
            best_chrom = pop(bi,:);
        end

        % ── Convergence check ────────────────────────────────────────
        if abs(prev_best - best_fit) < fitTol
            stall_count = stall_count + 1;
        else
            stall_count = 0;
        end
        prev_best = best_fit;

        if stall_count >= 5
            fprintf('   GA converged at gen %d  fitness=%.6e\n', gen, best_fit);
            break;
        end

        if mod(gen,50) == 0
            fprintf('   GA gen %3d/%d  best_fit=%.4e\n', gen, maxGen, best_fit);
        end
    end

    % ── Write best solution back ─────────────────────────────────────────
    mu_a_out(refine_idx) = best_chrom;
    mu_a_out = max(cfg.bg_mu_a*0.1, min(cfg.ga.upperMuA, mu_a_out));

    fprintf('   GA done. μa range [%.4f, %.4f] mm^-1\n', ...
            min(mu_a_out), max(mu_a_out));
end

%% ── Helper: evaluate fitness for each chromosome ───────────────────────
function fit = evaluate_population(pop, refine_idx, mu_a_base, mu_sp, mesh, cfg, M_meas_vec)
    popSize = size(pop,1);
    nSrc    = cfg.nSrc;
    nDet    = cfg.nDet;
    fit     = zeros(popSize, 1);
    for i = 1:popSize
        mu_a_test = mu_a_base;
        mu_a_test(refine_idx) = pop(i,:)';
        M_pred = zeros(nDet, nSrc);
        for s = 1:nSrc
            [~, det_I] = forward_cw_dot(mesh, mu_a_test, mu_sp, mesh.src(s,:), cfg);
            M_pred(:,s) = log(det_I);
        end
        fit(i) = sum((M_meas_vec - M_pred(:)).^2);
    end
end
