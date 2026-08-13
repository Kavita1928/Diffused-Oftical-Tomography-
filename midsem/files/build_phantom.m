function phantom = build_phantom(cfg)

    mesh = generate_mesh(cfg);

    nElem = size(mesh.tri, 1);

    % Scalars
    bg_mu_a  = cfg.bg_mu_a;
    bg_mu_sp = cfg.bg_mu_sp;

    % Element-wise vectors
    mu_a_true = bg_mu_a  * ones(nElem, 1);
    mu_sp_map = bg_mu_sp * ones(nElem, 1);

    % ── CORRECT centroid computation ─────────────────────────────
    nodes = mesh.nodes;
    tri   = mesh.tri;

    cx_e = (nodes(tri(:,1),1) + nodes(tri(:,2),1) + nodes(tri(:,3),1)) / 3;
    cy_e = (nodes(tri(:,1),2) + nodes(tri(:,2),2) + nodes(tri(:,3),2)) / 3;

    % ── Inclusions ───────────────────────────────────────────────
    inc = cfg.inclusions;
    nInc = numel(inc.shape);

    for k = 1:nInc
        switch lower(inc.shape{k})

            case 'circle'
                dist2 = (cx_e - inc.cx(k)).^2 + (cy_e - inc.cy(k)).^2;
                inside = dist2 <= inc.r(k)^2;

            case 'ellipse'
                a = inc.r(k);
                b = inc.r2(k);
                inside = ((cx_e - inc.cx(k)).^2 / a^2 + ...
                          (cy_e - inc.cy(k)).^2 / b^2) <= 1;

            otherwise
                error('Unknown inclusion shape');
        end

        mu_a_true(inside) = inc.mu_a(k);
    end

    % ── Diffusion coefficient ───────────────────────────────────
    D = 1 ./ (3 .* (mu_a_true + mu_sp_map));

    phantom.mu_a_true = mu_a_true;
    phantom.mu_sp     = mu_sp_map;
    phantom.D         = D;
    phantom.cfg       = cfg;
    phantom.mesh      = mesh;
end
