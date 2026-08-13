clc; clear; close all;

%% ==========================================================
% STEP 1: DOMAIN + SENSORS
% ==========================================================
radius = 25;
num_sensors = 12;   % reduced for speed

theta_s = linspace(0,2*pi,num_sensors+1)';
theta_s(end) = [];

boundary_nodes = [radius*cos(theta_s), radius*sin(theta_s)];

%% ==========================================================
% STEP 2: MESH (REDUCED SIZE → FASTER)
% ==========================================================
[X,Y] = meshgrid(linspace(-radius,radius,18));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2)) < radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

num_nodes = size(nodes,1);
num_tri = size(tri,1);

%% ==========================================================
% STEP 3: TRUE TUMOR (ONLY FOR SIMULATION)
% ==========================================================
centroids = zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

tumor_center = [10,5];
tumor_radius = 6;

dist = sqrt(sum((centroids - tumor_center).^2,2));
tumor_elements = dist < tumor_radius;

mu_a_true = 0.02*ones(num_tri,1);
mu_a_true(tumor_elements) = 0.08;

mu_s = 1.0;
g = 0.8;
mu_sp = mu_s*(1-g);

%% ==========================================================
% FUNCTION: FORWARD SOLVER (IMPROVED BC)
% ==========================================================
function Phi = forward_solver(nodes,tri,mu_a,mu_sp,source_node,radius)

Nnodes = size(nodes,1);
num_tri = size(tri,1);

K = sparse(Nnodes,Nnodes);
F = zeros(Nnodes,1);

for e=1:num_tri
    
    n = tri(e,:);
    x = nodes(n,1);
    y = nodes(n,2);
    
    A = polyarea(x,y);
    
    b = [y(2)-y(3); y(3)-y(1); y(1)-y(2)];
    c = [x(3)-x(2); x(1)-x(3); x(2)-x(1)];
    
    B = [b c]/(2*A);
    
    D = 1/(3*(mu_sp + mu_a(e)));
    
    Ke = D*A*(B*B');
    Me = mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K(n,n) = K(n,n) + Ke + Me;
end

% Improved boundary condition (approx Robin)
beta = 0.5;
for i=1:Nnodes
    if norm(nodes(i,:)) > radius*0.95
        K(i,i) = K(i,i) + beta;
    end
end

% Source
[~,idx] = min(sum((nodes-source_node).^2,2));
F(idx) = 1;

Phi = K\F;
end

%% ==========================================================
% STEP 4: SIMULATE MEASUREMENTS (WITH NOISE + LOG)
% ==========================================================
num_sources = num_sensors;
M_measured = [];

for s = 1:num_sources
    
    source = boundary_nodes(s,:);
    Phi = forward_solver(nodes,tri,mu_a_true,mu_sp,source,radius);
    
    for d = 1:num_sensors
        if d ~= s
            [~,idx] = min(sum((nodes-boundary_nodes(d,:)).^2,2));
            M_measured = [M_measured; Phi(idx)];
        end
    end
end

% Add noise (realistic)
M_measured = M_measured + 0.01*randn(size(M_measured));

% Log transform (important in DOT)
M_measured = log(abs(M_measured) + 1e-8);

%% ==========================================================
% STEP 5: INITIAL GUESS
% ==========================================================
mu_a = 0.02*ones(num_tri,1);

lambda = 0.05;
num_iter = 6;

%% ==========================================================
% STEP 6: INVERSE ITERATION (STABLE VERSION)
% ==========================================================
for iter = 1:num_iter
    
    disp(['Iteration ',num2str(iter)])
    
    % -------- Forward prediction --------
    M_pred = [];
    
    for s = 1:num_sources
        
        source = boundary_nodes(s,:);
        Phi = forward_solver(nodes,tri,mu_a,mu_sp,source,radius);
        
        for d = 1:num_sensors
            if d ~= s
                [~,idx] = min(sum((nodes-boundary_nodes(d,:)).^2,2));
                M_pred = [M_pred; Phi(idx)];
            end
        end
    end
    
    % Log transform
    M_pred = log(abs(M_pred) + 1e-8);
    
    % Normalize (important!)
    M_pred = M_pred / max(abs(M_pred));
    M_measured_norm = M_measured / max(abs(M_measured));
    
    % Residual
    dM = M_measured_norm - M_pred;
    
    %% -------- JACOBIAN (REDUCED COST) ----------
    J = zeros(length(dM), num_tri);
    
    for e = 1:num_tri
        
        mu_temp = mu_a;
        delta = 0.01*mu_a(e) + 1e-4;
        mu_temp(e) = mu_temp(e) + delta;
        
        M_pert = [];
        
        for s = 1:num_sources
            
            source = boundary_nodes(s,:);
            Phi = forward_solver(nodes,tri,mu_temp,mu_sp,source,radius);
            
            for d = 1:num_sensors
                if d ~= s
                    [~,idx] = min(sum((nodes-boundary_nodes(d,:)).^2,2));
                    M_pert = [M_pert; Phi(idx)];
                end
            end
        end
        
        M_pert = log(abs(M_pert) + 1e-8);
        M_pert = M_pert / max(abs(M_pert));
        
        J(:,e) = (M_pert - M_pred)/delta;
    end
    
    %% -------- REGULARIZED UPDATE ----------
    lambda = 0.1 * max(diag(J'*J));   % adaptive λ
    
    A = J'*J + lambda*eye(num_tri);
    b = J'*dM;
    
    dmu = A\b;
    
    % Update with constraints
    mu_a = mu_a + dmu;
    
    mu_a(mu_a < 0.001) = 0.001;
    mu_a(mu_a > 0.15)  = 0.15;
    
    % Convergence check
    if norm(dM) < 1e-4
        disp('Converged');
        break;
    end
    
end

%% ==========================================================
% STEP 7: VISUALIZATION
% ==========================================================
figure('Color','w');
trisurf(tri,nodes(:,1),nodes(:,2),mu_a,...
    'EdgeColor','none');
view(2);
axis equal;
colorbar;
colormap jet;
title('Improved Reconstructed Absorption Map');