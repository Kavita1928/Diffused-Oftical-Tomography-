clc;
clear;
close all;

%% ==========================================================
% STEP 1: DOMAIN + 16 SOURCES
% ==========================================================

radius = 25;
num_sources = 16;

theta = linspace(0,2*pi,num_sources+1)';
theta(end)=[];

boundary_nodes = [radius*cos(theta), radius*sin(theta)];
source_nodes   = boundary_nodes;

figure;
plot(radius*cos(linspace(0,2*pi,200)), ...
     radius*sin(linspace(0,2*pi,200)),'k','LineWidth',2);
hold on;
plot(source_nodes(:,1),source_nodes(:,2),'r*');
title('16 Sources Around Boundary');
axis equal; grid on;

%% ==========================================================
% STEP 2: MESH
% ==========================================================

[X,Y] = meshgrid(linspace(-radius,radius,30));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2))<radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

num_tri = size(tri,1);
Nnodes  = size(nodes,1);

%% ==========================================================
% STEP 3: TRUE TUMOR
% ==========================================================

centroids = zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

tumor_center = [8 5];
tumor_radius = 5;

dist = sqrt(sum((centroids-tumor_center).^2,2));
tumor_elements = dist < tumor_radius;

mu_a_bg = 0.02;
mu_s_bg = 1.0;

mu_a_true = mu_a_bg*ones(num_tri,1);
mu_a_true(tumor_elements)=0.15;

mu_s = mu_s_bg*ones(num_tri,1);

g=0.8;
beta=1;

%% ==========================================================
% STEP 4: MATRIX ASSEMBLY FUNCTION
% ==========================================================

function K = buildK(mu_a,mu_s,tri,nodes,radius,g,beta)

num_tri = size(tri,1);
Nnodes  = size(nodes,1);

K = sparse(Nnodes,Nnodes);

for e=1:num_tri
    
    n = tri(e,:);
    x = nodes(n,1);
    y = nodes(n,2);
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

for i=1:Nnodes
    if norm(nodes(i,:))>radius*0.95
        K(i,i)=K(i,i)+beta;
    end
end
end

%% ==========================================================
% STEP 5: FORWARD SIMULATION
% ==========================================================

K_true = buildK(mu_a_true,mu_s,tri,nodes,radius,g,beta);
K_bg   = buildK(mu_a_bg*ones(num_tri,1),mu_s,tri,nodes,radius,g,beta);

Phi_true = zeros(Nnodes,num_sources);
Phi_bg   = zeros(Nnodes,num_sources);

for s=1:num_sources
    
    F=zeros(Nnodes,1);
    [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
    F(srcIndex)=1;
    
    Phi_true(:,s)=K_true\F;
    Phi_bg(:,s)=K_bg\F;
end

%% ==========================================================
% STEP 6: BUILD MEASUREMENT VECTOR (LOG RATIO)
% ==========================================================

det_nodes = boundary_nodes;
detIndex = zeros(size(det_nodes,1),1);

for i=1:size(det_nodes,1)
    [~,detIndex(i)] = min(sum((nodes-det_nodes(i,:)).^2,2));
end

M_true = Phi_true(detIndex,:);
M_bg   = Phi_bg(detIndex,:);

Measurement = log(abs(M_bg)./(abs(M_true)+1e-8));
Measurement = Measurement(:);

%% ==========================================================
% STEP 7: LEAST SQUARE RECONSTRUCTION
% ==========================================================

mu_est = mu_a_bg*ones(num_tri,1);
lambda = 0.2;
maxIter = 4;
delta = 0.003;

for iter=1:maxIter
    
    K_est = buildK(mu_est,mu_s,tri,nodes,radius,g,beta);
    
    Phi_est=zeros(Nnodes,num_sources);
    
    for s=1:num_sources
        F=zeros(Nnodes,1);
        [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
        F(srcIndex)=1;
        Phi_est(:,s)=K_est\F;
    end
    
    M_est = Phi_est(detIndex,:);
    Meas_est = log(abs(M_bg)./(abs(M_est)+1e-8));
    Meas_est = Meas_est(:);
    
    J = zeros(length(Meas_est),num_tri);
    
    for e=1:num_tri
        
        mu_temp = mu_est;
        mu_temp(e)=mu_temp(e)+delta;
        
        K_temp = buildK(mu_temp,mu_s,tri,nodes,radius,g,beta);
        
        Phi_temp=zeros(Nnodes,num_sources);
        for s=1:num_sources
            F=zeros(Nnodes,1);
            [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
            F(srcIndex)=1;
            Phi_temp(:,s)=K_temp\F;
        end
        
        M_temp = Phi_temp(detIndex,:);
        Meas_temp = log(abs(M_bg)./(abs(M_temp)+1e-8));
        Meas_temp = Meas_temp(:);
        
        J(:,e)=(Meas_temp-Meas_est)/delta;
    end
    
    Delta=(J'*J + lambda*eye(num_tri))\(J'*(Measurement-Meas_est));
    
    mu_est=mu_est+Delta;
    mu_est(mu_est<0.005)=0.005;
end

%% ==========================================================
% STEP 8: FINAL RECONSTRUCTION
% ==========================================================

figure;
patch('Faces',tri,'Vertices',nodes,...
      'FaceVertexCData',mu_est,...
      'FaceColor','flat','EdgeColor','none');
axis equal;
colormap hot;
colorbar;
caxis([0 0.2]);
title('Reconstructed Absorption Map (16 Sources)');
