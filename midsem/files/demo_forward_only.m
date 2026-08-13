%% demo_forward_only.m
% Runs ONLY the forward problem for a quick sanity check.
% No reconstruction – just verifies the FEM solver produces sensible
% fluence maps and boundary intensities.
%
% Run this first to verify your MATLAB path is set correctly:
%   >> cd <path_to_DOT_hybrid_recon>
%   >> demo_forward_only

clear; clc;

fprintf('=== Forward solver sanity check ===\n\n');

% Use Phantom 2 config (80 mm domain, 1 inclusion)
cfg = struct();
cfg.domainR    = 80;
cfg.nSrc       = 16;
cfg.nDet       = 16;
cfg.bg_mu_a    = 0.025;
cfg.bg_mu_sp   = 2.0;
cfg.A_hat      = 2.737;
cfg.meshN      = 300;
cfg.inclusions = struct( ...
    'shape', {{'circle'}}, ...
    'cx',{20},'cy',{-20},'r',{20},'mu_a',{0.2});

% Build mesh
fprintf('Building mesh...\n');
mesh = generate_mesh(cfg);

% Build phantom
fprintf('Building phantom...\n');
phantom = build_phantom(cfg);

% Forward solve for source 1
fprintf('Solving forward problem for source 1...\n');
src_pos = mesh.src(1,:);
[Phi, det_I] = forward_cw_dot(mesh, phantom.mu_a_true, phantom.mu_sp, src_pos, cfg);

fprintf('   Source position: (%.1f, %.1f) mm\n', src_pos(1), src_pos(2));
fprintf('   Fluence range: [%.3e, %.3e]\n', min(Phi), max(Phi));
fprintf('   Detector intensities (first 4): ');
fprintf('%.3e ', det_I(1:min(4,end)));
fprintf('\n\n');

% Plot fluence map
figure('Name','Forward Solver – Fluence Map','Position',[100 100 600 500]);
patch('Faces',mesh.tri,'Vertices',mesh.nodes,'FaceVertexCData',log(abs(Phi) + 1e-30),...
      'FaceColor','flat','EdgeColor','none');
colormap jet; colorbar;
hold on;
plot(mesh.src(:,1),mesh.src(:,2),'w^','MarkerSize',7,'MarkerFaceColor','w');
plot(mesh.det(:,1),mesh.det(:,2),'wo','MarkerSize',6,'MarkerFaceColor','y');
theta = linspace(0,2*pi,200);
plot(mesh.R*cos(theta),mesh.R*sin(theta),'k-','LineWidth',1.5);
title('log(Φ) – Photon Fluence (Source 1)');
xlabel('x (mm)'); ylabel('y (mm)'); axis equal tight;
fprintf('Forward check complete.\n');
