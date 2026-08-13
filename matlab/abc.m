clc;
clear;
close all;

%% ==========================================================
% STEP 1: CREATE OBJECT GEOMETRY
% ==========================================================

disp('Step 1: Creating circular tissue domain...');

R = 1;
numPts = 150;

theta = 2*pi*rand(numPts,1);
r = R*sqrt(rand(numPts,1));

x = r.*cos(theta);
y = r.*sin(theta);

theta_b = linspace(0,2*pi,60)';
xb = R*cos(theta_b);
yb = R*sin(theta_b);

x = [x; xb];
y = [y; yb];

figure;
scatter(x,y,'.');
axis equal;
title('Step 1: Generated Points');


%% ==========================================================
% STEP 2: DELAUNAY TRIANGULATION
% ==========================================================

disp('Step 2: Performing Delaunay triangulation...');

DT = delaunayTriangulation(x,y);
tri = DT.ConnectivityList;
nodes = DT.Points;
boundaryNodes = unique(DT.freeBoundary);

figure;
triplot(tri,nodes(:,1),nodes(:,2));
axis equal;
title('Step 2: FEM Mesh');


%% ==========================================================
% STEP 3: DEFINE TRUE OPTICAL PROPERTIES (Tumor)
% ==========================================================

disp('Step 3: Defining tumor absorption...');

mu_a_bg = 0.02 * ones(size(nodes,1),1);
mu_s = 1.0 * ones(size(nodes,1),1);

tumor_center = [0.3 0.2];
tumor_radius = 0.25;

mu_a_true = mu_a_bg;

dist = sqrt((nodes(:,1)-tumor_center(1)).^2 + ...
            (nodes(:,2)-tumor_center(2)).^2);

tumor_nodes = dist < tumor_radius;
mu_a_true(tumor_nodes) = 0.08;

figure;
trisurf(tri,nodes(:,1),nodes(:,2),mu_a_true,'EdgeColor','none');
view(2); axis equal; colorbar;
title('Step 3: True Absorption (Tumor Visible)');
colormap hot;
caxis([0.02 0.08]);


%% ==========================================================
% STEP 4: MULTI-SOURCE TRUE MEASUREMENTS
% ==========================================================

disp('Step 4: Computing forward diffusion measurements...');

numSources = 4;
step = floor(length(boundaryNodes)/numSources);
sourceNodes = boundaryNodes(1:step:end);

M_true = [];

for s = 1:length(sourceNodes)
    
    sourceNode = sourceNodes(s);
    detectorNodes = setdiff(boundaryNodes, sourceNode);
    
    Phi_true = forward_solver(nodes, tri, mu_a_true, mu_s, sourceNode, boundaryNodes);
    M_true = [M_true; Phi_true(detectorNodes)];
end

disp('Forward solution complete.');

figure;
plot(M_true,'LineWidth',2);
title('Step 4: Detector Measurements');
xlabel('Measurement Index');
ylabel('Intensity');


%% ==========================================================
% STEP 5: ITERATIVE GAUSS-NEWTON RECONSTRUCTION
% ==========================================================

disp('Step 5: Starting iterative reconstruction...');

mu_a = mu_a_bg;       % Initial guess
lambda = 0.005;
maxIter = 6;

for iter = 1:maxIter
    
    disp(['Iteration ', num2str(iter)]);
    
    % ---- Forward prediction ----
    M_pred = [];
    for s = 1:length(sourceNodes)
        sourceNode = sourceNodes(s);
        detectorNodes = setdiff(boundaryNodes, sourceNode);
        Phi = forward_solver(nodes, tri, mu_a, mu_s, sourceNode, boundaryNodes);
        M_pred = [M_pred; Phi(detectorNodes)];
    end
    
    DeltaM = M_true - M_pred;
    
    % ---- Build Jacobian ----
    numElem = size(tri,1);
    J = zeros(length(DeltaM), numElem);
    delta = 0.003;
    rowIndex = 1;
    
    for s = 1:length(sourceNodes)
        
        sourceNode = sourceNodes(s);
        detectorNodes = setdiff(boundaryNodes, sourceNode);
        
        Phi_base = forward_solver(nodes, tri, mu_a, mu_s, sourceNode, boundaryNodes);
        M_base = Phi_base(detectorNodes);
        
        for e = 1:numElem
            
            mu_temp = mu_a;
            nodes_e = tri(e,:);
            mu_temp(nodes_e) = mu_temp(nodes_e) + delta;
            
            Phi_pert = forward_solver(nodes, tri, mu_temp, mu_s, sourceNode, boundaryNodes);
            M_pert = Phi_pert(detectorNodes);
            
            J(rowIndex:rowIndex+length(detectorNodes)-1,e) = ...
                (M_pert - M_base)/delta;
        end
        
        rowIndex = rowIndex + length(detectorNodes);
    end
    
    % ---- Solve update ----
    Delta_mu_elem = (J'*J + lambda*eye(numElem)) \ (J'*DeltaM);
    
    % ---- Update absorption ----
    for e = 1:numElem
        mu_a(tri(e,:)) = mu_a(tri(e,:)) + Delta_mu_elem(e);
    end
    
    mu_a(mu_a < 0.001) = 0.001;  % positivity constraint
    
end

disp('Reconstruction complete.');

figure;
trisurf(tri,nodes(:,1),nodes(:,2),mu_a,'EdgeColor','none');
view(2); axis equal; colorbar;
title('Step 5: Reconstructed Absorption');
colormap hot;
caxis([0.02 0.08]);

%% ==========================================================
% STEP 6: DEFINE OPTICAL PROPERTIES
% ==========================================================

disp('Step 6: Defining optical properties');

mu_a_background = 0.02;
mu_a_tumor = 0.08;
mu_s = 1.0;
g = 0.8;
mu_sp = mu_s*(1-g);

mu_elem_true = mu_a_background * ones(num_tri,1);
mu_elem_true(inclusion_idx) = mu_a_tumor;


%% ==========================================================
% STEP 7: FORWARD DIFFUSION SOLVE
% ==========================================================

disp('Step 7: Solving forward diffusion equation');

sourceIndex = 1; % first boundary node
detectorIndex = 1:size(boundary_nodes,1);

Phi_true = forward_solver(pts,tri_idx,mu_elem_true,mu_sp,sourceIndex);

M_true = Phi_true(detectorIndex);

figure;
plot(M_true,'LineWidth',2);
title('Step 7: Simulated Detector Measurements');
grid on;


%% ==========================================================
% STEP 8: RECONSTRUCTION (ITERATIVE LEAST SQUARE)
% ==========================================================

disp('Step 8: Reconstructing absorption map');

mu_elem_est = mu_a_background * ones(num_tri,1);
lambda = 0.01;
maxIter = 5;

for iter = 1:maxIter
    
    Phi_est = forward_solver(pts,tri_idx,mu_elem_est,mu_sp,sourceIndex);
    M_est = Phi_est(detectorIndex);
    
    DeltaM = M_true - M_est;
    
    J = zeros(length(detectorIndex), num_tri);
    delta = 0.002;
    
    for e = 1:num_tri
        
        mu_temp = mu_elem_est;
        mu_temp(e) = mu_temp(e) + delta;
        
        Phi_pert = forward_solver(pts,tri_idx,mu_temp,mu_sp,sourceIndex);
        J(:,e) = (Phi_pert(detectorIndex) - M_est)/delta;
    end
    
    Delta_mu = (J'*J + lambda*eye(num_tri)) \ (J'*DeltaM);
    
    mu_elem_est = mu_elem_est + Delta_mu;
    mu_elem_est(mu_elem_est < 0.005) = 0.005;
end


%% ==========================================================
% STEP 9: FINAL OBJECT DETECTION (CLEAR IMAGE)
% ==========================================================

figure('Color','w');
patch('Faces',tri_idx,...
      'Vertices',pts,...
      'FaceVertexCData',mu_elem_est,...
      'FaceColor','flat',...
      'EdgeColor','none');

axis equal;
colorbar;
colormap hot;
caxis([mu_a_background mu_a_tumor]);
title('Step 9: FINAL Detected Object');
grid on;

disp('Reconstruction complete.');


%% ==========================================================
% FORWARD SOLVER FUNCTION (PDE)
% ==========================================================

function Phi = forward_solver(nodes, tri, mu_a, mu_s, sourceNode, boundaryNodes)

Nnodes = size(nodes,1);
Nelem  = size(tri,1);

K = sparse(Nnodes,Nnodes);
M = sparse(Nnodes,Nnodes);

D = 1./(3*(mu_a + mu_s));

for e = 1:Nelem
    
    n = tri(e,:);
    x_e = nodes(n,1);
    y_e = nodes(n,2);
    A = polyarea(x_e,y_e);
    
    b = [y_e(2)-y_e(3);
         y_e(3)-y_e(1);
         y_e(1)-y_e(2)];
     
    c = [x_e(3)-x_e(2);
         x_e(1)-x_e(3);
         x_e(2)-x_e(1)];
     
    B = [b c]/(2*A);
    
    D_local = mean(D(n));
    mu_local = mean(mu_a(n));
    
    Ke = D_local * A * (B*B');
    Me = mu_local * A/12 * [2 1 1;1 2 1;1 1 2];
    
    K(n,n) = K(n,n) + Ke;
    M(n,n) = M(n,n) + Me;
end

F = zeros(Nnodes,1);
F(sourceNode) = 1;

for i = 1:length(boundaryNodes)
    idx = boundaryNodes(i);
    K(idx,:) = 0;
    K(:,idx) = 0;
    K(idx,idx) = 1;
    F(idx) = 0;
end

Phi = (K + M)\F;

end
