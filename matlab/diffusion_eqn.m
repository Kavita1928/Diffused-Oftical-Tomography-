clc;
clear;
close all;

%% ==========================================================
% STEP 1: CREATE CIRCULAR TISSUE DOMAIN
% ==========================================================

disp('Creating tissue domain...');

R = 1;
numPts = 120;   % Reduced for speed

theta = 2*pi*rand(numPts,1);
r = R*sqrt(rand(numPts,1));

x = r.*cos(theta);
y = r.*sin(theta);

theta_b = linspace(0,2*pi,40)';
xb = R*cos(theta_b);
yb = R*sin(theta_b);

x = [x; xb];
y = [y; yb];

DT = delaunayTriangulation(x,y);
tri = DT.ConnectivityList;
nodes = DT.Points;

boundaryNodes = unique(DT.freeBoundary);

figure;
triplot(tri,nodes(:,1),nodes(:,2));
axis equal;
title('Tissue Mesh');


%% ==========================================================
% STEP 2: BACKGROUND AND TUMOR PROPERTIES
% ==========================================================

mu_a_bg = 0.02 * ones(size(nodes,1),1);
mu_s_bg = 1.0  * ones(size(nodes,1),1);

% ---- Tumor ----
tumor_center = [0.3 0.2];
tumor_radius = 0.25;

mu_a_true = mu_a_bg;
mu_s_true = mu_s_bg;

dist = sqrt((nodes(:,1)-tumor_center(1)).^2 + ...
            (nodes(:,2)-tumor_center(2)).^2);

tumor_nodes = dist < tumor_radius;

mu_a_true(tumor_nodes) = 0.08;  % Higher absorption

figure;
triplot(tri,nodes(:,1),nodes(:,2),'Color',[0.8 0.8 0.8]); hold on;
plot(nodes(tumor_nodes,1),nodes(tumor_nodes,2),'r.');
axis equal;
title('True Tumor Location');


%% ==========================================================
% STEP 3: MULTI-SOURCE FORWARD SIMULATION
% ==========================================================

disp('Running forward simulations...');

numSources = 4;  % Keep small for speed
step = floor(length(boundaryNodes)/numSources);
sourceNodes = boundaryNodes(1:step:end);

M_bg_all = [];
M_tumor_all = [];

for s = 1:length(sourceNodes)
    
    sourceNode = sourceNodes(s);
    detectorNodes = setdiff(boundaryNodes, sourceNode);
    
    Phi_bg = forward_solver(nodes, tri, mu_a_bg, mu_s_bg, sourceNode, boundaryNodes);
    Phi_t  = forward_solver(nodes, tri, mu_a_true, mu_s_true, sourceNode, boundaryNodes);
    
    M_bg_all    = [M_bg_all;    Phi_bg(detectorNodes)];
    M_tumor_all = [M_tumor_all; Phi_t(detectorNodes)];
end

DeltaM = M_tumor_all - M_bg_all;

disp('Forward simulation complete.');


%% ==========================================================
% STEP 4: BUILD JACOBIAN (PERTURBATION METHOD)
% ==========================================================

disp('Building Jacobian...');

numElem = size(tri,1);
J = zeros(length(DeltaM), numElem);

delta = 0.002;
rowIndex = 1;

for s = 1:length(sourceNodes)
    
    sourceNode = sourceNodes(s);
    detectorNodes = setdiff(boundaryNodes, sourceNode);
    
    Phi_bg = forward_solver(nodes, tri, mu_a_bg, mu_s_bg, sourceNode, boundaryNodes);
    M_bg = Phi_bg(detectorNodes);
    
    for e = 1:numElem
        
        mu_temp = mu_a_bg;
        nodes_e = tri(e,:);
        mu_temp(nodes_e) = mu_temp(nodes_e) + delta;
        
        Phi_pert = forward_solver(nodes, tri, mu_temp, mu_s_bg, sourceNode, boundaryNodes);
        M_pert = Phi_pert(detectorNodes);
        
        J(rowIndex:rowIndex+length(detectorNodes)-1,e) = ...
            (M_pert - M_bg)/delta;
    end
    
    rowIndex = rowIndex + length(detectorNodes);
end

disp('Jacobian complete.');


%% ==========================================================
% STEP 5: TIKHONOV REGULARIZATION
% ==========================================================

lambda = 0.001;

Delta_mu_elem = (J'*J + lambda*eye(numElem)) \ (J'*DeltaM);


%% ==========================================================
% STEP 6: MAP ELEMENT RECONSTRUCTION TO NODES
% ==========================================================

mu_recon = mu_a_bg;

for e = 1:numElem
    mu_recon(tri(e,:)) = mu_recon(tri(e,:)) + Delta_mu_elem(e);
end


%% ==========================================================
% STEP 7: VISUALIZE RECONSTRUCTION
% ==========================================================

figure;
trisurf(tri,nodes(:,1),nodes(:,2),mu_recon,'EdgeColor','none');
view(2);
axis equal;
colorbar;
title('Reconstructed Absorption Map');
colormap jet;


%% ==========================================================
% FORWARD SOLVER FUNCTION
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
