%% forward_cw_dot.m
% Solves the steady-state CW diffusion equation using FEM (Galerkin WR).
%
% Paper Eq.(1) in steady state:
%   -∇·(D ∇Φ) + μa Φ = S
% with Robin BC:  Φ + 2·D·Â·(n̂·∇Φ) = 0
%
% Assembly follows standard P1 (linear) triangular FEM.
%
% INPUTS
%   mesh     – mesh struct
%   mu_a     – [nElem x 1]  absorption map
%   mu_sp    – [nElem x 1]  reduced scattering map
%   src_pos  – [1 x 2]      (x,y) of point source
%   cfg      – config struct (needs cfg.A_hat)
% OUTPUT
%   Phi      – [nNode x 1]  photon fluence at every node
%   det_I    – [nDet  x 1]  interpolated fluence at detector positions

function [Phi, det_I] = forward_cw_dot(mesh, mu_a, mu_sp, src_pos, cfg)

    nNode = mesh.nNode;
    nElem = mesh.nElem;
    nodes = mesh.nodes;
    tri   = mesh.tri;
    A_hat = cfg.A_hat;   % = 2.737 for n=1.4

    % ── Diffusion coefficient per element ─────────────────────────────
    D_elem = 1 ./ (3 .* (mu_a + mu_sp));   % [nElem x 1]

    % ── Assemble global stiffness K and mass M ────────────────────────
    % Each triangular element contributes to:
    %   K_e = D_e * ∫ (∇φ_i · ∇φ_j) dΩ   (diffusion stiffness)
    %   M_e = μa_e * ∫ φ_i φ_j dΩ         (absorption mass)
    %
    % For a linear triangle with nodes (x1,y1),(x2,y2),(x3,y3):
    %   Area_e = 0.5*|det([x2-x1, x3-x1; y2-y1, y3-y1])|
    %   ∇φ = [b1 b2 b3; c1 c2 c3] / (2*Area)
    %   K_e = D_e * Area_e * (b*b' + c*c') / (4*Area_e^2)
    %         = D_e / (4*Area_e) * (b*b' + c*c')
    %   M_e = μa_e * Area_e/12 * (1+δ_ij) matrix → [2 1 1; 1 2 1; 1 1 2]/12

    I_vec = zeros(9*nElem, 1);
    J_vec = zeros(9*nElem, 1);
    V_vec = zeros(9*nElem, 1);
    idx   = 0;

    for e = 1:nElem
        n_idx = tri(e,:);           % global node indices [1x3]
        xy    = nodes(n_idx, :);    % [3x2]

        x1=xy(1,1); y1=xy(1,2);
        x2=xy(2,1); y2=xy(2,2);
        x3=xy(3,1); y3=xy(3,2);

        % Edge vectors
        b = [y2-y3; y3-y1; y1-y2];   % [3x1]
        c = [x3-x2; x1-x3; x2-x1];   % [3x1]

        Area = 0.5 * abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1));
        if Area < 1e-15, continue; end

        De   = D_elem(e);
        mua_e = mu_a(e);

        % Element stiffness (diffusion) + mass (absorption)
        Ke = (De / (4*Area)) * (b*b' + c*c');        % [3x3]
        Me = (mua_e * Area / 12) * (eye(3) + ones(3)); % [3x3]  diag=2/12, off=1/12

        Ae = Ke + Me;   % [3x3]

        % Scatter into triplet format
        for i=1:3
            for j=1:3
                idx = idx+1;
                I_vec(idx) = n_idx(i);
                J_vec(idx) = n_idx(j);
                V_vec(idx) = Ae(i,j);
            end
        end
    end

    A_global = sparse(I_vec(1:idx), J_vec(1:idx), V_vec(1:idx), nNode, nNode);

    % ── Robin boundary condition ──────────────────────────────────────
    % Contribution along each boundary edge: (1/(2*A_hat)) * ∫ φ_i φ_j ds
    % For an edge of length L: [2 1; 1 2]*L/6 * (1/(2*A_hat))
    bndIdx = mesh.bndIdx;
    nBnd   = length(bndIdx);
    for k = 1:nBnd
        n1 = bndIdx(k);
        n2 = bndIdx(mod(k,nBnd)+1);
        p1 = nodes(n1,:);
        p2 = nodes(n2,:);
        L  = norm(p2-p1);
        B_edge = (L/6) * (1/(2*A_hat)) * [2 1; 1 2];
        A_global(n1,n1) = A_global(n1,n1) + B_edge(1,1);
        A_global(n1,n2) = A_global(n1,n2) + B_edge(1,2);
        A_global(n2,n1) = A_global(n2,n1) + B_edge(2,1);
        A_global(n2,n2) = A_global(n2,n2) + B_edge(2,2);
    end

    % ── Source vector (point source → nearest node) ───────────────────
    dist2src = sum((nodes - src_pos).^2, 2);
    [~, src_node] = min(dist2src);

    % Nearest node to each boundary node? No – nearest interior node
    b_rhs = zeros(nNode, 1);
    b_rhs(src_node) = 1.0;   % unit source strength

    % ── Solve  A·Φ = b ───────────────────────────────────────────────
    Phi = A_global \ b_rhs;

    % ── Detector intensities (bilinear interpolation at det positions) ─
    nDet  = size(mesh.det, 1);
    det_I = zeros(nDet, 1);
    for d = 1:nDet
        det_I(d) = interp_on_mesh(mesh, Phi, mesh.det(d,:));
    end

    % Guard against negative/zero (numerical artefacts in log space)
    det_I = max(det_I, 1e-30);
end

%% ── Helper: interpolate FEM solution at arbitrary (x,y) ────────────────
function val = interp_on_mesh(mesh, Phi, pt)
% Finds the element containing pt and uses barycentric interpolation.
    nodes = mesh.nodes;
    tri   = mesh.tri;
    val   = 0;
    for e = 1:size(tri,1)
        n = tri(e,:);
        xy = nodes(n,:);
        % Barycentric coordinates
        T  = [xy(2,:)-xy(1,:); xy(3,:)-xy(1,:)];
        r  = pt - xy(1,:);
        try
            lam = T' \ r';
        catch
            continue
        end
        lam1 = lam(1); lam2 = lam(2); lam0 = 1-lam1-lam2;
        if lam0 >= -1e-9 && lam1 >= -1e-9 && lam2 >= -1e-9
            val = lam0*Phi(n(1)) + lam1*Phi(n(2)) + lam2*Phi(n(3));
            return
        end
    end
    % Fallback: nearest node
    dist2 = sum((nodes - pt).^2, 2);
    [~,nn] = min(dist2);
    val = Phi(nn);
end
