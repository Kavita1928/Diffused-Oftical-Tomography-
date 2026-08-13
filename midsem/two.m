clc;
clear;
close all;

%% ==========================================================
% STEP 1: DEFINE DOMAIN + 2 SOURCES
% ==========================================================

radius = 25;
num_sensors = 16;

theta = linspace(0,2*pi,200);
figure('Color','w');
plot(radius*cos(theta),radius*sin(theta),'k','LineWidth',2);
hold on;

theta_s = linspace(0,2*pi,num_sensors+1)';
theta_s(end) = [];

boundary_nodes = [radius*cos(theta_s), radius*sin(theta_s)];

% ---- Two opposite sources ----
source_nodes = [boundary_nodes(1,:);
                boundary_nodes(9,:)];  % opposite side

% detectors = remaining nodes
detector_nodes = boundary_nodes;

plot(source_nodes(:,1),source_nodes(:,2),'r*','MarkerSize',12,'LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');

legend('Boundary','Sources','Detectors');
title('Step 1: Two Sources Placement');
axis equal; grid on;

%% ==========================================================
% STEP 2: DELAUNAY + TUMOR (same as before)
% ==========================================================

[X,Y] = meshgrid(linspace(-radius,radius,25));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2)) < radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

num_tri = size(tri,1);

centroids = zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

tumor_center = [10,5];
tumor_radius = 6;

dist = sqrt(sum((centroids - tumor_center).^2,2));
tumor_elements = dist < tumor_radius;

%% ==========================================================
% STEP 3: OPTICAL PROPERTIES
% ==========================================================

mu_a_background = 0.02;
mu_s_background = 1.0;

mu_a_tumor = 0.08;
mu_s_tumor = 1.5;

g = 0.8;

mu_a = mu_a_background*ones(num_tri,1);
mu_s = mu_s_background*ones(num_tri,1);

mu_a(tumor_elements) = mu_a_tumor;
mu_s(tumor_elements) = mu_s_tumor;

mu_sp = mu_s*(1-g);

%% ==========================================================
% STEP 4: BUILD MATRIX (same for both sources)
% ==========================================================

Nnodes = size(nodes,1);
K = sparse(Nnodes,Nnodes);

for e = 1:num_tri
    
    n = tri(e,:);
    x = nodes(n,1);
    y = nodes(n,2);
    A = polyarea(x,y);
    
    b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
    c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
    B=[b c]/(2*A);
    
    D = 1/(3*(mu_sp(e)+mu_a(e)));
    
    Ke=D*A*(B*B');
    Me=mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K(n,n)=K(n,n)+Ke+Me;
end

% Robin boundary
beta=1;
for i=1:Nnodes
    if norm(nodes(i,:))>radius*0.95
        K(i,i)=K(i,i)+beta;
    end
end

%% ==========================================================
% STEP 5: SOLVE FOR BOTH SOURCES
% ==========================================================

Phi_all = zeros(Nnodes,2);

for s=1:2
    
    F = zeros(Nnodes,1);
    [~,srcIndex] = min(sum((nodes-source_nodes(s,:)).^2,2));
    F(srcIndex)=1;
    
    Phi_all(:,s)=K\F;
end

%% ==========================================================
% STEP 6: INTENSITY MAPS
% ==========================================================

figure;
for s=1:2
    subplot(1,2,s)
    trisurf(tri,nodes(:,1),nodes(:,2),Phi_all(:,s),...
        'EdgeColor','none');
    view(2); axis equal;
    colormap jet; colorbar;
    title(['Source ',num2str(s)]);
end

%% ==========================================================
% STEP 7: COMBINED INTENSITY
% ==========================================================

Phi_combined = mean(Phi_all,2);

figure;
trisurf(tri,nodes(:,1),nodes(:,2),Phi_combined,...
    'EdgeColor','none');
view(2); axis equal;
colormap jet; colorbar;
title('Combined Intensity (2 Sources)');

%% ==========================================================
% STEP 8: LOG INTENSITY
% ==========================================================

Phi_log = -log(abs(Phi_combined)+1e-8);

figure;
trisurf(tri,nodes(:,1),nodes(:,2),Phi_log,...
    'EdgeColor','none');
view(2); axis equal;
colormap hot; colorbar;
title('Log Intensity (2 Sources)');

%% ==========================================================
% STEP 9: CONTRAST MAP
% ==========================================================

% Background solve
mu_a_bg_only = mu_a_background*ones(num_tri,1);
mu_sp_bg = mu_s_background*(1-g)*ones(num_tri,1);

K_bg = sparse(Nnodes,Nnodes);

for e=1:num_tri
    n=tri(e,:);
    x=nodes(n,1); y=nodes(n,2);
    A=polyarea(x,y);
    b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
    c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
    B=[b c]/(2*A);
    
    D_bg=1/(3*(mu_sp_bg(e)+mu_a_bg_only(e)));
    Ke=D_bg*A*(B*B');
    Me=mu_a_bg_only(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K_bg(n,n)=K_bg(n,n)+Ke+Me;
end

for i=1:Nnodes
    if norm(nodes(i,:))>radius*0.95
        K_bg(i,i)=K_bg(i,i)+beta;
    end
end

Phi_bg = zeros(Nnodes,2);
for s=1:2
    F=zeros(Nnodes,1);
    [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
    F(srcIndex)=1;
    Phi_bg(:,s)=K_bg\F;
end

Contrast = mean(Phi_bg,2) - Phi_combined;

figure;
trisurf(tri,nodes(:,1),nodes(:,2),Contrast,...
    'EdgeColor','none');
view(2); axis equal;
colormap jet; colorbar;
title('Tumor Contrast Map (2 Sources)');
