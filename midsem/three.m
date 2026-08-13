clc;
clear;
close all;

%% ==========================================================
% STEP 1: DOMAIN + 4 SOURCES + DETECTORS
% ==========================================================

radius = 25;
num_sensors = 16;

theta = linspace(0,2*pi,num_sensors+1)';
theta(end) = [];

boundary_nodes = [radius*cos(theta), radius*sin(theta)];

numSources = 4;
step = floor(num_sensors/numSources);
sourceIndices = 1:step:num_sensors;

source_nodes = boundary_nodes(sourceIndices,:);
detector_nodes = boundary_nodes;
detector_nodes(sourceIndices,:) = [];

figure;
plot(radius*cos(linspace(0,2*pi,200)), ...
     radius*sin(linspace(0,2*pi,200)),'k','LineWidth',2);
hold on;
plot(source_nodes(:,1),source_nodes(:,2),'r*','MarkerSize',12,'LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');
title('Step 1: 4 Sources and Detectors');
axis equal; grid on;

%% ==========================================================
% STEP 2: DELAUNAY TRIANGULATION
% ==========================================================

[X,Y] = meshgrid(linspace(-radius,radius,25));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2))<radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

figure;
triplot(tri,nodes(:,1),nodes(:,2),'Color',[0.7 0.7 0.7]);
hold on;
plot(source_nodes(:,1),source_nodes(:,2),'r*','MarkerSize',12);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');
title('Step 2: Delaunay Mesh');
axis equal; grid on;

%% ==========================================================
% STEP 3: CENTROIDS
% ==========================================================

num_tri = size(tri,1);
centroids = zeros(num_tri,2);

for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

figure;
triplot(tri,nodes(:,1),nodes(:,2),'Color',[0.8 0.8 0.8]);
hold on;
plot(centroids(:,1),centroids(:,2),'r.');
title('Step 3: Triangle Centroids');
axis equal; grid on;

%% ==========================================================
% STEP 4: DEFINE TUMOR
% ==========================================================

tumor_center = [10 5];
tumor_radius = 6;

dist = sqrt(sum((centroids-tumor_center).^2,2));
tumor_elements = find(dist<tumor_radius);

figure;
triplot(tri,nodes(:,1),nodes(:,2),'Color',[0.8 0.8 0.8]);
hold on;
for k=tumor_elements'
    fill(nodes(tri(k,:),1),nodes(tri(k,:),2),'r','EdgeColor','none');
end
title('Step 4: True Tumor Location');
axis equal; grid on;

%% ==========================================================
% STEP 5: OPTICAL PROPERTIES
% ==========================================================

mu_a_bg = 0.02;
mu_s_bg = 1.0;

mu_a_tumor = 0.08;
mu_s_tumor = 1.5;

g = 0.8;

mu_a = mu_a_bg*ones(num_tri,1);
mu_s = mu_s_bg*ones(num_tri,1);

mu_a(tumor_elements)=mu_a_tumor;
mu_s(tumor_elements)=mu_s_tumor;

%% ==========================================================
% STEP 6: BUILD TRUE FORWARD MATRIX
% ==========================================================

Nnodes = size(nodes,1);
beta = 1;

K_true = sparse(Nnodes,Nnodes);

for e=1:num_tri
    
    n = tri(e,:);
    x = nodes(n,1);
    y = nodes(n,2);
    
    A = polyarea(x,y);
    
    b = [y(2)-y(3); y(3)-y(1); y(1)-y(2)];
    c = [x(3)-x(2); x(1)-x(3); x(2)-x(1)];
    
    B = [b c]/(2*A);
    
    mu_sp = mu_s(e)*(1-g);
    D = 1/(3*(mu_sp+mu_a(e)));
    
    Ke = D*A*(B*B');
    Me = mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K_true(n,n)=K_true(n,n)+Ke+Me;
end

for i=1:Nnodes
    if norm(nodes(i,:))>radius*0.95
        K_true(i,i)=K_true(i,i)+beta;
    end
end

%% ==========================================================
% STEP 7: MULTI-SOURCE MEASUREMENTS
% ==========================================================

numDetectors=size(detector_nodes,1);
detectorIndex=zeros(numDetectors,1);

for i=1:numDetectors
    diff=nodes-detector_nodes(i,:);
    [~,detectorIndex(i)]=min(sum(diff.^2,2));
end

M_measured=[];

for s=1:length(sourceIndices)
    
    src=source_nodes(s,:);
    [~,srcIndex]=min(sum((nodes-src).^2,2));
    
    F=zeros(Nnodes,1);
    F(srcIndex)=1;
    
    Phi=K_true\F;
    M_measured=[M_measured; Phi(detectorIndex)];
end

figure;
plot(M_measured,'LineWidth',2);
title('Step 7: Detector Measurements');
grid on;

%% ==========================================================
% STEP 8: RECONSTRUCTION
% ==========================================================

mu_a_est = mu_a_bg*ones(num_tri,1);
lambda = 0.05;
maxIter = 5;

for iter=1:maxIter
    
    J_total=[];
    M_est_total=[];
    
    for s=1:length(sourceIndices)
        
        src=source_nodes(s,:);
        [~,srcIndex]=min(sum((nodes-src).^2,2));
        
        K_est=sparse(Nnodes,Nnodes);
        
        for e=1:num_tri
            
            n=tri(e,:);
            x=nodes(n,1); y=nodes(n,2);
            A=polyarea(x,y);
            
            b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
            c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
            
            B=[b c]/(2*A);
            
            mu_sp=mu_s_bg*(1-g);
            D=1/(3*(mu_sp+mu_a_est(e)));
            
            Ke=D*A*(B*B');
            Me=mu_a_est(e)*A/12*[2 1 1;1 2 1;1 1 2];
            
            K_est(n,n)=K_est(n,n)+Ke+Me;
        end
        
        for i=1:Nnodes
            if norm(nodes(i,:))>radius*0.95
                K_est(i,i)=K_est(i,i)+beta;
            end
        end
        
        F=zeros(Nnodes,1);
        F(srcIndex)=1;
        
        Phi_est=K_est\F;
        M_est=Phi_est(detectorIndex);
        M_est_total=[M_est_total;M_est];
        
        delta=0.002;
        J_s=zeros(numDetectors,num_tri);
        
        for e=1:num_tri
            
            mu_temp=mu_a_est;
            mu_temp(e)=mu_temp(e)+delta;
            
            K_temp=K_est;
            
            Phi_temp=K_temp\F;
            J_s(:,e)=(Phi_temp(detectorIndex)-M_est)/delta;
        end
        
        J_total=[J_total;J_s];
    end
    
    DeltaM=M_measured-M_est_total;
    Delta_mu=(J_total'*J_total+lambda*eye(num_tri))\(J_total'*DeltaM);
    
    mu_a_est=mu_a_est+Delta_mu;
    mu_a_est(mu_a_est<0.005)=0.005;
    
    disp(['Iteration ',num2str(iter),' done']);
end

%% ==========================================================
% STEP 9: FINAL DETECTED TUMOR
% ==========================================================

figure;
patch('Faces',tri,'Vertices',nodes,...
      'FaceVertexCData',mu_a_est,...
      'FaceColor','flat','EdgeColor','none');

axis equal;
colorbar;
colormap hot;
title('Final Reconstructed Tumor');
