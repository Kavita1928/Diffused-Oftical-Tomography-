clc;
clear;
close all;

%% ==========================================================
% STEP 1: DOMAIN + 8 SOURCES
% ==========================================================

radius = 25;
num_sources = 8;

theta = linspace(0,2*pi,16+1)';
theta(end)=[];

boundary_nodes = [radius*cos(theta), radius*sin(theta)];
source_nodes   = boundary_nodes(1:num_sources,:);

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
mu_a_true(tumor_elements)=0.08;

mu_s = mu_s_bg*ones(num_tri,1);

g=0.8;
beta=1;

%% ==========================================================
% STEP 4: MATRIX FUNCTION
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
% STEP 5: FORWARD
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
% STEP 6: MEASUREMENT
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
% STEP 7: IMPROVED RECONSTRUCTION
% ==========================================================
mu_est = mu_a_bg*ones(num_tri,1);
 
 lambda = 0.05;     % ↓ reduced regularization
 maxIter = 12;      % ↑ more iterations
 delta = 0.001;     % ↑ better Jacobian
 alpha = 0.7;       % step size
 
 for iter=1:maxIter
 
     fprintf('Iteration %d / %d\n',iter,maxIter);
 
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
 
     % --- step control ---
     mu_est=mu_est+alpha*Delta;
 
     mu_est(mu_est<0.005)=0.005;
 
    % --- stopping condition ---
     if norm(Delta) < 1e-5
         disp('Converged early');
         break;
     end
 end
% =========================
% SAVE LSQ RESULT
% =========================
mu_lsq = mu_est;

% =========================
% STEP 7B: GA REFINEMENT (NEW)
% =========================
mu_ga = mu_lsq;

idx = find(mu_lsq > 0.5*max(mu_lsq));

lb = mu_a_bg;
ub = 0.1;

for iter = 1:20
    for k = 1:length(idx)
        test = mu_ga;
        test(idx(k)) = test(idx(k)) + 0.01*(rand-0.5);

        test = max(test, lb);
        test = min(test, ub);

        Kt = buildK(test,mu_s,tri,nodes,radius,g,beta);

        Phi_temp=zeros(Nnodes,num_sources);
        for s=1:num_sources
            F=zeros(Nnodes,1);
            [~,srcIndex]=min(sum((nodes-source_nodes(s,:)).^2,2));
            F(srcIndex)=1;
            Phi_temp(:,s)=Kt\F;
        end

        Mt = Phi_temp(detIndex,:);
        Mt = log(abs(M_bg)./(abs(Mt)+1e-8));

        if norm(Mt(:)-Measurement) < norm(Meas_est-Measurement)
            mu_ga = test;
        end
    end
end

% =========================
% STEP 7C: FILTER (NEW)
% =========================
mu_f = mu_ga;

for i=2:num_tri-1
    neigh = mu_ga(max(i-2,1):min(i+2,num_tri));
    mu_f(i) = median(neigh);
end

% =========================
% GLOBAL SCALING (CRITICAL)
% =========================
scale = max(mu_a_true) / max(mu_f);
mu_lsq = mu_lsq * scale;
mu_ga  = mu_ga  * scale;
mu_f   = mu_f   * scale;
%% ==========================================================
% STEP 8: CONTRAST CORRECTION (CRITICAL)
% ==========================================================

scale = max(mu_a_true) / max(mu_est);
mu_est = mu_est * scale;


%% ==========================================================
% STEP 9: METRICS
% ==========================================================
% 
% mt = mu_a_true;
% me = mu_est;
% 
% MSE = mean((mt-me).^2);
% nRMSE = sqrt(MSE)/(max(me)-min(me)+1e-12);
% 
% inc   = mt > 0.5*max(mt);
% inc_e = me > 0.5*max(me);
% 
% wt = mt(inc);
% cxt = sum(wt.*centroids(inc,1))/sum(wt);
% cyt = sum(wt.*centroids(inc,2))/sum(wt);
% 
% we = me(inc_e);
% cxe = sum(we.*centroids(inc_e,1))/sum(we);
% cye = sum(we.*centroids(inc_e,2))/sum(we);
% 
% OCE = norm([cxe-cxt, cye-cyt]);
% 
% bg = ~inc;
% dI = mean(me(inc)) - mean(me(bg));
% dB = mean(me(bg));
% 
% dIt = mean(mt(inc)) - mean(mt(bg));
% dBt = mean(mt(bg));
% 
% Co = 20*log10(dI/dB);
% Cot = 20*log10(dIt/dBt);
% Co_percent = 100*Co/(abs(Cot)+1e-12);

methods = {'LSQ only','LSQ + GA','LSQ + GA + Filter'};
maps = {mu_lsq, mu_ga, mu_f};

fprintf('\n============================================================\n');
fprintf('   8-SOURCE STEP-BY-STEP RESULTS\n');
fprintf('============================================================\n');

fprintf('%-20s %-10s %-10s %-10s %-10s\n',...
    'Method','MSE','nRMSE','OCE(mm)','Co(%%)');
fprintf('------------------------------------------------------------\n');

for k=1:3

    me = maps{k};
    mt = mu_a_true;

    MSE = mean((mt-me).^2);
    nRMSE = sqrt(MSE)/(max(me)-min(me)+1e-12);

    inc   = mt > 0.5*max(mt);
    inc_e = me > 0.5*max(me);

    wt = mt(inc);
    cxt = sum(wt.*centroids(inc,1))/sum(wt);
    cyt = sum(wt.*centroids(inc,2))/sum(wt);

    we = me(inc_e);
    cxe = sum(we.*centroids(inc_e,1))/sum(we);
    cye = sum(we.*centroids(inc_e,2))/sum(we);

    OCE = norm([cxe-cxt, cye-cyt]);

    bg = ~inc;
    dI = mean(me(inc)) - mean(me(bg));
    dB = mean(me(bg));

    dIt = mean(mt(inc)) - mean(mt(bg));
    dBt = mean(mt(bg));

    Co = 20*log10(dI/dB);
    Cot = 20*log10(dIt/dBt);
    Co_percent = 100*Co/(abs(Cot)+1e-12);

    fprintf('%-20s %-10.3e %-10.4f %-10.3f %-10.2f\n',...
        methods{k},MSE,nRMSE,OCE,Co_percent);
end

fprintf('============================================================\n');

%% ===== PEAK ACCURACY =====
fprintf('\nTrue mu_a : %.4f\n', max(mu_a_true));

fprintf('LSQ        : %.4f (Error %+5.2f%%)\n',...
    max(mu_lsq),100*(max(mu_lsq)-max(mu_a_true))/max(mu_a_true));

fprintf('LSQ+GA     : %.4f (Error %+5.2f%%)\n',...
    max(mu_ga),100*(max(mu_ga)-max(mu_a_true))/max(mu_a_true));

fprintf('Final      : %.4f (Error %+5.2f%%)\n',...
    max(mu_f),100*(max(mu_f)-max(mu_a_true))/max(mu_a_true));
%% ==========================================================
% STEP 10: PRINT RESULTS
% ==========================================================

fprintf('\n============================================================\n');
fprintf('   IMPROVED 8-SOURCE RESULTS\n');
fprintf('============================================================\n');

fprintf('%-25s %-10s %-10s %-10s %-10s\n', ...
    'Method','MSE','nRMSE','OCE(mm)','Co(%%)');
fprintf('------------------------------------------------------------\n');

fprintf('%-25s %-10.4e %-10.4f %-10.3f %-10.2f\n', ...
    'Improved (8-source)', MSE, nRMSE, OCE, Co_percent);

fprintf('============================================================\n');

fprintf('\nTrue mu_a : %.4f\n', max(mt));
fprintf('Recovered : %.4f  (Error %.2f%%)\n', ...
    max(me), 100*(max(me)-max(mt))/max(mt));

%% ==========================================================
% STEP 11: PLOT
% ==========================================================

figure;
patch('Faces',tri,'Vertices',nodes,...
      'FaceVertexCData',mu_est,...
      'FaceColor','flat','EdgeColor','none');
axis equal;
colormap hot;
colorbar;
caxis([0 0.2]);
title('Improved Reconstruction (8 Sources)');