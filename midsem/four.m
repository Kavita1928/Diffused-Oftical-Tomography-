clc; clear; close all;

%% ==========================================================
% STEP 1: DOMAIN + 4 SOURCES & DETECTORS
% ==========================================================
radius = 25;
num_sd = 4;

theta = linspace(0,2*pi,num_sd+1)';
theta(end)=[];

% Sources
source_nodes = [radius*cos(theta), radius*sin(theta)];

% Detectors (shifted)
theta_det = theta + pi/num_sd;
detector_nodes = [radius*cos(theta_det), radius*sin(theta_det)];

% Plot
figure;
plot(radius*cos(linspace(0,2*pi,200)),radius*sin(linspace(0,2*pi,200)),'k','LineWidth',2);
hold on;
plot(source_nodes(:,1),source_nodes(:,2),'ro','LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bs','LineWidth',2);
title('4 Sources & Detectors');
axis equal; grid on;

%% ==========================================================
% STEP 2: MESH
% ==========================================================
[X,Y] = meshgrid(linspace(-radius,radius,25));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2))<radius*0.95,:);

all_nodes = [source_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

num_tri = size(tri,1);
Nnodes  = size(nodes,1);

%% ==========================================================
% STEP 3: TRUE MODEL
% ==========================================================
mu_a_bg = 0.02;
mu_a_true = mu_a_bg*ones(num_tri,1);

tumor_center = [10,5];
tumor_radius = 6;

centroids = zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

dist = sqrt(sum((centroids - tumor_center).^2,2));
mu_a_true(dist < tumor_radius) = 0.08;

mu_s = 1.0*ones(num_tri,1);
g = 0.8;
beta = 1;

%% ==========================================================
% FUNCTION: BUILD MATRIX
% ==========================================================
function K = buildK(mu_a,mu_s,tri,nodes,radius,g,beta)

Nnodes = size(nodes,1);
K = sparse(Nnodes,Nnodes);

for e=1:size(tri,1)
    n = tri(e,:);
    x = nodes(n,1); y = nodes(n,2);
    A = polyarea(x,y);
    
    b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
    c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
    B=[b c]/(2*A);
    
    mu_sp = mu_s(e)*(1-g);
    D = 1/(3*(mu_sp+mu_a(e)));
    
    Ke=D*A*(B*B');
    Me=mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K(n,n)=K(n,n)+Ke+Me;
end

% Robin BC
for i=1:Nnodes
    if norm(nodes(i,:))>radius*0.95
        K(i,i)=K(i,i)+beta;
    end
end
end

%% ==========================================================
% STEP 4: FORWARD
% ==========================================================
K_true = buildK(mu_a_true,mu_s,tri,nodes,radius,g,beta);
K_bg   = buildK(mu_a_bg*ones(num_tri,1),mu_s,tri,nodes,radius,g,beta);

Phi_true = zeros(Nnodes,num_sd);
Phi_bg   = zeros(Nnodes,num_sd);

for s=1:num_sd
    F=zeros(Nnodes,1);
    [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
    F(srcIndex)=1;
    
    Phi_true(:,s)=K_true\F;
    Phi_bg(:,s)=K_bg\F;
end

%% ==========================================================
% STEP 5: MEASUREMENTS (FIXED)
% ==========================================================
detIndex = zeros(num_sd,1);

for i=1:num_sd
    [~,detIndex(i)] = min(sum((nodes-detector_nodes(i,:)).^2,2));
end

M_true = Phi_true(detIndex,:);
M_bg   = Phi_bg(detIndex,:);

Measurement = log((M_bg + 1e-9)./(M_true + 1e-9));
Measurement = Measurement(:);

%% ==========================================================
% STEP 6: RECONSTRUCTION (IMPROVED)
% ==========================================================
mu_est = mu_a_bg*ones(num_tri,1);

lambda = 0.01;     % smaller regularization
maxIter = 15;      % more iterations

for iter=1:maxIter
    
    fprintf('\nIteration %d\n',iter);
    
    K_est = buildK(mu_est,mu_s,tri,nodes,radius,g,beta);
    
    % Forward
    Phi_est=zeros(Nnodes,num_sd);
    for s=1:num_sd
        F=zeros(Nnodes,1);
        [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
        F(srcIndex)=1;
        Phi_est(:,s)=K_est\F;
    end
    
    % Measurements
    M_est = Phi_est(detIndex,:);
    Meas_est = log((M_bg + 1e-9)./(M_est + 1e-9));
    Meas_est = Meas_est(:);
    
    delta_y = Measurement - Meas_est;
    
    % Adjoint
    Phi_adj = zeros(Nnodes,num_sd);
    for d=1:num_sd
        Q=zeros(Nnodes,1);
        Q(detIndex(d))=1;
        Phi_adj(:,d)=K_est\Q;
    end
    
    % Jacobian (FIXED)
    J = zeros(num_sd*num_sd,num_tri);
    row=1;
    
    for s=1:num_sd
        for d=1:num_sd
            for e=1:num_tri
                nodes_e = tri(e,:);
                J(row,e) = -sum(Phi_est(nodes_e,s) .* Phi_adj(nodes_e,d))/3;
            end
            row=row+1;
        end
    end
    
    % Update (STABLE)
    Delta=(J'*J + lambda*eye(num_tri))\(J'*delta_y);
    mu_est = mu_est + 0.5 * Delta;
    
    % Clamp values
    mu_est(mu_est < 0.005) = 0.005;
    mu_est(mu_est > 0.1)   = 0.1;
end

%% ==========================================================
% STEP 7: VISUALIZATION
% ==========================================================
mu_true_node = elem_to_node(tri, mu_a_true, Nnodes);
mu_est_node  = elem_to_node(tri, mu_est, Nnodes);

figure;

subplot(1,2,1)
trisurf(tri,nodes(:,1),nodes(:,2),mu_true_node,'EdgeColor','none');
view(2); axis equal; colorbar; title('True \mu_a');

subplot(1,2,2)
trisurf(tri,nodes(:,1),nodes(:,2),mu_est_node,'EdgeColor','none');
view(2); axis equal; colorbar; title('Reconstructed \mu_a');

%% ==========================================================
% FUNCTION: ELEMENT TO NODE
% ==========================================================
function node_vals = elem_to_node(tri, elem_vals, Nnodes)

node_vals = zeros(Nnodes,1);
count = zeros(Nnodes,1);

for e=1:size(tri,1)
    for j=1:3
        n = tri(e,j);
        node_vals(n) = node_vals(n) + elem_vals(e);
        count(n) = count(n) + 1;
    end
end

% ---- FIX: avoid division by zero ----
count(count == 0) = 1;

node_vals = node_vals ./ count;

% ---- FIX: remove NaN/Inf ----
node_vals(isnan(node_vals)) = 0;
node_vals(isinf(node_vals)) = 0;

end