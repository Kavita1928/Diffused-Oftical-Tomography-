clc; clear; close all;

%% ==========================================================
% STEP 1: DOMAIN + SENSORS
% ==========================================================
radius = 25;
num_sensors = 16;

theta_s = linspace(0,2*pi,num_sensors+1)';
theta_s(end) = [];

boundary_nodes = [radius*cos(theta_s), radius*sin(theta_s)];

%% ==========================================================
% STEP 2: MESH
% ==========================================================
[X,Y] = meshgrid(linspace(-radius,radius,22));
internal_pts = [X(:),Y(:)];
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2)) < radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

DT = delaunayTriangulation(all_nodes);
tri = DT.ConnectivityList;
nodes = DT.Points;

Nnodes  = size(nodes,1);
num_tri = size(tri,1);

%% ==========================================================
% STEP 3: TRUE MODEL (ONLY FOR SIMULATION)
% ==========================================================
centroids = zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:) = mean(nodes(tri(i,:),:));
end

tumor_center = [10,5];
tumor_radius = 6;

dist = sqrt(sum((centroids - tumor_center).^2,2));
tumor_elements = dist < tumor_radius;

g = 0.8;
mu_a_true = 0.02*ones(num_tri,1);
mu_s_true = 1.0*ones(num_tri,1);

mu_a_true(tumor_elements) = 0.08;
mu_s_true(tumor_elements) = 1.5;

mu_sp_true = mu_s_true*(1-g);

A_hat = 2.737;

%% ==========================================================
% STEP 4: MEASUREMENTS (LOG MODEL + NOISE)
% ==========================================================
M_measured = collect_all(nodes,tri,mu_a_true,mu_sp_true,...
                         A_hat,boundary_nodes,num_sensors,radius);

% Add noise
M_measured = M_measured + 0.01*randn(size(M_measured));

%% ==========================================================
% STEP 5: INITIAL GUESS
% ==========================================================
mu_a = 0.02*ones(num_tri,1);
mu_sp = 1.0*(1-g)*ones(num_tri,1);

%% ==========================================================
% STEP 6: BACKWARD ITERATIVE RECONSTRUCTION
% ==========================================================
for iter = 1:10
    
    disp(['Iteration ',num2str(iter)])
    
    % Forward prediction
    M_pred = collect_all(nodes,tri,mu_a,mu_sp,...
                         A_hat,boundary_nodes,num_sensors,radius);
    
    % NORMALIZATION
    M_measured_n = M_measured / max(abs(M_measured));
    M_pred_n     = M_pred     / max(abs(M_pred));
    
    dM = M_measured_n - M_pred_n;
    
    % Jacobian (ADJOINT)
    J = adjoint_J(nodes,tri,mu_a,mu_sp,A_hat,...
                  boundary_nodes,num_sensors,radius);
    
    % Adaptive regularization
    lambda = 0.05 * max(diag(J'*J));
    
    % Solve inverse
    dmu = (J'*J + lambda*eye(num_tri)) \ (J'*dM);
    
    % Damping (VERY IMPORTANT)
    alpha = 0.3;
    mu_a = mu_a + alpha*dmu;
    
    % Bounds
    mu_a(mu_a < 1e-4) = 1e-4;
    mu_a(mu_a > 0.15) = 0.15;
    
    % Stop condition
    if norm(dM) < 1e-4
        disp('Converged');
        break;
    end
end

%% ==========================================================
% STEP 7: VISUALIZATION
% ==========================================================
figure('Color','w');
trisurf(tri,nodes(:,1),nodes(:,2),zeros(Nnodes,1),...
    ele2node(tri,Nnodes,mu_a),'EdgeColor','none');
view(2); axis equal; colorbar; colormap jet;
title('Final Reconstructed Absorption');

%% ==========================================================
% ================= FUNCTIONS ===============================
%% ==========================================================

function M = collect_all(nodes,tri,mu_a,mu_sp,A_hat,bnd,ns,radius)
    M = [];
    for s = 1:ns
        [K,~] = assemble(nodes,tri,mu_a,mu_sp,A_hat,radius);
        F = source(nodes,bnd(s,:),size(nodes,1));
        Phi = K\F;
        for d = 1:ns
            if d~=s
                [~,di] = min(sum((nodes-bnd(d,:)).^2,2));
                M = [M; log(abs(Phi(di))+1e-8)];
            end
        end
    end
end

function [K,F] = assemble(nodes,tri,mu_a,mu_sp,A_hat,radius)
    N = size(nodes,1);
    K = sparse(N,N); F=zeros(N,1);
    
    for e=1:size(tri,1)
        n = tri(e,:);
        x = nodes(n,1); y = nodes(n,2);
        
        A = polyarea(x,y);
        b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
        c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
        B=[b c]/(2*A);
        
        D = 1/(3*(mu_a(e)+mu_sp(e)));
        
        Ke = D*A*(B*B');
        Me = mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
        
        K(n,n)=K(n,n)+Ke+Me;
    end
    
    % Robin BC
    for e=1:size(tri,1)
        n=tri(e,:);
        D=1/(3*(mu_a(e)+mu_sp(e)));
        for k=1:3
            n1=n(k); n2=n(mod(k,3)+1);
            if norm(nodes(n1,:))>radius*0.9 && norm(nodes(n2,:))>radius*0.9
                L=norm(nodes(n1,:)-nodes(n2,:));
                coeff=L/(12*D*A_hat);
                K([n1 n2],[n1 n2]) = K([n1 n2],[n1 n2]) + coeff*[2 1;1 2];
            end
        end
    end
end

function F = source(nodes,pos,N)
    F=zeros(N,1);
    [~,i]=min(sum((nodes-pos).^2,2));
    F(i)=1;
end

function J = adjoint_J(nodes,tri,mu_a,mu_sp,A_hat,bnd,ns,radius)
    Ntri = size(tri,1);
    Nnodes = size(nodes,1);
    J=zeros(ns*(ns-1),Ntri);
    
    [K,~] = assemble(nodes,tri,mu_a,mu_sp,A_hat,radius);
    
    % element areas
    Ae=zeros(Ntri,1);
    for e=1:Ntri
        n=tri(e,:);
        x=nodes(n,1); y=nodes(n,2);
        Ae(e)=polyarea(x,y);
    end
    
    row=0;
    for s=1:ns
        Fs = source(nodes,bnd(s,:),Nnodes);
        Phi_f = K\Fs;
        Phi_f_e = mean(Phi_f(tri),2);
        
        for d=1:ns
            if d~=s
                row=row+1;
                Fd = source(nodes,bnd(d,:),Nnodes);
                Phi_a = K\Fd;
                Phi_a_e = mean(Phi_a(tri),2);
                
                J(row,:) = (Phi_f_e .* Phi_a_e .* Ae)';
            end
        end
    end
end

function mu_node = ele2node(tri,Nnodes,mu_ele)
    sumv=zeros(Nnodes,1); count=zeros(Nnodes,1);
    for e=1:size(tri,1)
        for k=1:3
            n=tri(e,k);
            sumv(n)=sumv(n)+mu_ele(e);
            count(n)=count(n)+1;
        end
    end
    mu_node = sumv./max(count,1);
end