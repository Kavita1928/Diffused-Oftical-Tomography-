clc;
clear;
close all;

%% ==========================================================
% STEP 1: CREATE MESH
% ==========================================================

disp('Step 1: Creating FEM mesh');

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

DT = delaunayTriangulation(x,y);
tri = DT.ConnectivityList;
nodes = DT.Points;
boundaryNodes = unique(DT.freeBoundary);

figure;
triplot(tri,nodes(:,1),nodes(:,2));
axis equal;
title('Step 1: FEM Mesh');


%% ==========================================================
% STEP 2: TRUE ABSORPTION (TUMOR)
% ==========================================================

disp('Step 2: Defining tumor');

mu_a_bg = 0.02;
mu_s = 1.0;
g = 0.8;
mu_sp = mu_s*(1-g);

Nelem = size(tri,1);
mu_true = mu_a_bg*ones(Nelem,1);

% Compute element centroids properly
cx = zeros(Nelem,1);
cy = zeros(Nelem,1);

for e = 1:Nelem
    n = tri(e,:);
    cx(e) = mean(nodes(n,1));
    cy(e) = mean(nodes(n,2));
end

tumor_center = [0.3 0.2];
tumor_radius = 0.25;

dist = sqrt((cx-tumor_center(1)).^2 + ...
            (cy-tumor_center(2)).^2);

mu_true(dist < tumor_radius) = 0.08;

figure;
trisurf(tri,nodes(:,1),nodes(:,2),zeros(size(nodes,1),1),...
        'FaceVertexCData',mu_true,...
        'FaceColor','flat','EdgeColor','none');
view(2); axis equal; colorbar;
colormap hot;
caxis([0.02 0.08]);
title('Step 2: True Absorption');


%% ==========================================================
% STEP 3: FORWARD SOLVE
% ==========================================================

disp('Step 3: Solving forward diffusion');

sourceNode = boundaryNodes(1);
detectorNodes = boundaryNodes;

Phi_true = forward_solver(nodes,tri,mu_true,mu_sp,sourceNode);

M_true = Phi_true(detectorNodes);

figure;
plot(M_true,'LineWidth',2);
title('Step 3: Detector Measurements');


%% ==========================================================
% STEP 4: LEAST SQUARE ITERATIVE RECONSTRUCTION
% ==========================================================

disp('Step 4: Least Squares Reconstruction');

mu_est = mu_a_bg*ones(Nelem,1);
lambda = 0.01;
maxIter = 4;

for iter = 1:maxIter
    
    Phi = forward_solver(nodes,tri,mu_est,mu_sp,sourceNode);
    M_pred = Phi(detectorNodes);
    
    DeltaM = M_true - M_pred;
    
    J = zeros(length(detectorNodes),Nelem);
    delta = 0.002;
    
    for e = 1:Nelem
        mu_temp = mu_est;
        mu_temp(e) = mu_temp(e) + delta;
        Phi_pert = forward_solver(nodes,tri,mu_temp,mu_sp,sourceNode);
        J(:,e) = (Phi_pert(detectorNodes)-M_pred)/delta;
    end
    
    Delta_mu = (J'*J + lambda*eye(Nelem)) \ (J'*DeltaM);
    
    mu_est = mu_est + Delta_mu;
    mu_est(mu_est < 0.005) = 0.005;
end

figure;
trisurf(tri,nodes(:,1),nodes(:,2),zeros(size(nodes,1),1),...
        'FaceVertexCData',mu_est,...
        'FaceColor','flat','EdgeColor','none');
view(2); axis equal; colorbar;
colormap hot;
caxis([0.02 0.08]);
title('Step 4: LS Reconstruction');


%% ==========================================================
% STEP 5: THRESHOLD REGION SELECTION
% ==========================================================

disp('Step 5: Selecting high absorption region');

threshold = 0.5*max(mu_est);
region = mu_est > threshold;

figure;
trisurf(tri,nodes(:,1),nodes(:,2),zeros(size(nodes,1),1),...
        'FaceVertexCData',double(region),...
        'FaceColor','flat','EdgeColor','none');
view(2); axis equal;
title('Step 5: Region Selected for GA');


%% ==========================================================
% STEP 6: GENETIC ALGORITHM REFINEMENT
% ==========================================================

disp('Step 6: Running Genetic Algorithm');

lb = 0.025;
ub = 0.8;

nvars = sum(region);

fitness = @(x) ga_fitness(x,nodes,tri,mu_est,region,...
                          mu_sp,sourceNode,detectorNodes,M_true);

options = optimoptions('ga',...
    'Display','iter',...
    'PopulationSize',100,...
    'MaxGenerations',50);

x_opt = ga(fitness,nvars,[],[],[],[],...
           lb*ones(nvars,1),...
           ub*ones(nvars,1),[],options);

mu_final = mu_est;
mu_final(region) = x_opt;

figure;
trisurf(tri,nodes(:,1),nodes(:,2),zeros(size(nodes,1),1),...
        'FaceVertexCData',mu_final,...
        'FaceColor','flat','EdgeColor','none');
view(2); axis equal; colorbar;
colormap hot;
caxis([0.02 0.08]);
title('Step 6: Hybrid LS + GA Reconstruction');

disp('Hybrid reconstruction complete');


%% ==========================================================
% FORWARD SOLVER (STEADY DIFFUSION)
% ==========================================================

function Phi = forward_solver(nodes,tri,mu_elem,mu_sp,sourceNode)

Nnodes = size(nodes,1);
Nelem = size(tri,1);

K = sparse(Nnodes,Nnodes);
F = zeros(Nnodes,1);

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
    
    D = 1/(3*(mu_sp + mu_elem(e)));
    
    Ke = D*A*(B*B');
    Me = mu_elem(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K(n,n) = K(n,n) + Ke + Me;
end

% Robin boundary condition
beta = 1;
for i = 1:Nnodes
    if norm(nodes(i,:)) > 0.99
        K(i,i) = K(i,i) + beta;
    end
end

F(sourceNode) = 1;

Phi = K\F;

end


%% ==========================================================
% GA FITNESS FUNCTION
% ==========================================================

function f = ga_fitness(x,nodes,tri,mu_est,region,...
                        mu_sp,sourceNode,detectorNodes,M_true)

mu_temp = mu_est;
mu_temp(region) = x;

Phi = forward_solver(nodes,tri,mu_temp,mu_sp,sourceNode);
M_pred = Phi(detectorNodes);

f = norm(M_pred - M_true)^2;

end
