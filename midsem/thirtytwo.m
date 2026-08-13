clc; clear; close all;

%% ===================== STEP 1: GEOMETRY =====================
radius = 25;
num_sd = 32;   % UPDATED

theta = linspace(0,2*pi,num_sd+1)'; theta(end)=[];

% Sources
source_nodes = [radius*cos(theta), radius*sin(theta)];

% Detectors (interleaved)
theta_det = theta + pi/num_sd;
detector_nodes = [radius*cos(theta_det), radius*sin(theta_det)];

%% ===================== STEP 2: MESH (HIGHER RESOLUTION) =====================
[X,Y]=meshgrid(linspace(-radius,radius,40));   % finer mesh
pts=[X(:),Y(:)];
pts=pts(sqrt(sum(pts.^2,2))<radius*0.95,:);

nodes=[source_nodes; pts];
DT=delaunayTriangulation(nodes);
tri=DT.ConnectivityList;

num_tri=size(tri,1);
Nnodes=size(nodes,1);

%% ===================== STEP 3: TRUE MODEL =====================
mu_a_bg=0.02;
mu_a_true=mu_a_bg*ones(num_tri,1);

centroids=zeros(num_tri,2);
for i=1:num_tri
    centroids(i,:)=mean(nodes(tri(i,:),:));
end

tumor_center=[10 5];
tumor_radius=6;

dist=sqrt(sum((centroids-tumor_center).^2,2));
mu_a_true(dist<tumor_radius)=0.08;

mu_s=ones(num_tri,1);
g=0.8; beta=1;

%% ===================== BUILD MATRIX =====================
function K=buildK(mu_a,mu_s,tri,nodes,radius,g,beta)
N=size(nodes,1);
K=sparse(N,N);

for e=1:size(tri,1)
    n=tri(e,:);
    x=nodes(n,1); y=nodes(n,2);
    A=polyarea(x,y);
    
    b=[y(2)-y(3);y(3)-y(1);y(1)-y(2)];
    c=[x(3)-x(2);x(1)-x(3);x(2)-x(1)];
    B=[b c]/(2*A);
    
    mu_sp=mu_s(e)*(1-g);
    D=1/(3*(mu_sp+mu_a(e)));
    
    Ke=D*A*(B*B');
    Me=mu_a(e)*A/12*[2 1 1;1 2 1;1 1 2];
    
    K(n,n)=K(n,n)+Ke+Me;
end

for i=1:N
    if norm(nodes(i,:))>radius*0.95
        K(i,i)=K(i,i)+beta;
    end
end
end

%% ===================== STEP 4: FORWARD =====================
K_true=buildK(mu_a_true,mu_s,tri,nodes,radius,g,beta);

Phi_true=zeros(Nnodes,num_sd);

for s=1:num_sd
    F=zeros(Nnodes,1);
    [~,idx]=min(sum((nodes-source_nodes(s,:)).^2,2));
    F(idx)=1;
    Phi_true(:,s)=K_true\F;
end

%% ===================== STEP 5: MEASUREMENTS =====================
detIndex=zeros(num_sd,1);
for i=1:num_sd
    [~,detIndex(i)]=min(sum((nodes-detector_nodes(i,:)).^2,2));
end

M_true=Phi_true(detIndex,:);
Measurement=M_true(:);

%% ===================== STEP 6: ITERATIVE =====================
mu_est=mu_a_bg*ones(num_tri,1);

maxIter=30;   % increased

for iter=1:maxIter
    
    fprintf('Iteration %d\n',iter);
    
    K_est=buildK(mu_est,mu_s,tri,nodes,radius,g,beta);
    
    %% ---- Forward ----
    Phi_est=zeros(Nnodes,num_sd);
    for s=1:num_sd
        F=zeros(Nnodes,1);
        [~,idx]=min(sum((nodes-source_nodes(s,:)).^2,2));
        F(idx)=1;
        Phi_est(:,s)=K_est\F;
    end
    
    %% ---- Measurement ----
    M_est=Phi_est(detIndex,:);
    Meas_est=M_est(:);
    
    delta_y = Measurement - Meas_est;
    
    %% ---- Adjoint ----
    Phi_adj=zeros(Nnodes,num_sd);
    for d=1:num_sd
        Q=zeros(Nnodes,1);
        Q(detIndex(d))=1;
        Phi_adj(:,d)=K_est\Q;
    end
    
    %% ---- Jacobian ----
    J=zeros(num_sd*num_sd,num_tri);
    row=1;
    
    for s=1:num_sd
        for d=1:num_sd
            for e=1:num_tri
                
                nodes_e=tri(e,:);
                A = polyarea(nodes(nodes_e,1),nodes(nodes_e,2));
                
                phi_f = mean(Phi_est(nodes_e,s));
                phi_a = mean(Phi_adj(nodes_e,d));
                
                J(row,e) = -A * phi_f * phi_a;
            end
            row=row+1;
        end
    end
    
    % Normalize Jacobian
    J = J / (max(abs(J(:))) + 1e-12);
    
    %% ---- L-CURVE λ ----
    lambda_list = logspace(-4,-2,5);
    best_lambda = lambda_list(1);
    best_score = inf;
    
    for L = lambda_list
        Delta_test = (J'*J + L*eye(num_tri))\(J'*delta_y);
        score = norm(J*Delta_test - delta_y);
        
        if score < best_score
            best_score = score;
            best_lambda = L;
        end
    end
    
    lambda = best_lambda;
    
    %% ---- Solve ----
    Delta=(J'*J + lambda*eye(num_tri))\(J'*delta_y);
    
    %% ---- Update ----
    mu_est = mu_est + 1.5*Delta;   % stronger update
    
    mu_est(mu_est<0.005)=0.005;
    mu_est(mu_est>0.2)=0.2;
    
    % Contrast boost
    mu_est = mu_est .* (1 + 0.25*(mu_est > 0.04));
    
    %% ---- Convergence ----
    rel_error = norm(delta_y)/norm(Measurement);
    fprintf('Error = %e\n',rel_error);
    
    if rel_error < 1e-3
        break;
    end
end

%% ===================== STEP 7: GA =====================
threshold = 0.5 * max(mu_est);
idx_ref = find(mu_est > threshold);

pop_size = 20;
num_gen = 30;

pop = repmat(mu_est(idx_ref)',pop_size,1);

for gen=1:num_gen
    
    fitness=zeros(pop_size,1);
    
    for p=1:pop_size
        
        mu_temp = mu_est;
        mu_temp(idx_ref)=pop(p,:)';
        
        K_temp=buildK(mu_temp,mu_s,tri,nodes,radius,g,beta);
        
        Phi_temp=zeros(Nnodes,num_sd);
        for s=1:num_sd
            F=zeros(Nnodes,1);
            [~,idx]=min(sum((nodes-source_nodes(s,:)).^2,2));
            F(idx)=1;
            Phi_temp(:,s)=K_temp\F;
        end
        
        M_temp=Phi_temp(detIndex,:);
        fitness(p)=norm(M_true(:)-M_temp(:))^2;
    end
    
    [~,ind]=sort(fitness);
    pop=pop(ind,:);
    
    % 80% mutation
    for p=1:round(0.8*pop_size)
        pop(p,:) = pop(p,:) + 0.04*randn(size(pop(p,:)));
    end
end

mu_est(idx_ref)=pop(1,:)';

%% ===================== STEP 8: α-FILTER =====================
alpha = 0.2;
k = 4;

mu_filtered = mu_est;

for i=1:num_tri
    
    neighbors = find(vecnorm(centroids - centroids(i,:),2,2) < k);
    vals = mu_est(neighbors);
    
    vals = sort(vals);
    trim = round(alpha*length(vals)/2);
    
    if length(vals) > 2*trim
        vals = vals(trim+1:end-trim);
    end
    
    mu_filtered(i) = mean(vals);
end

mu_est = mu_filtered;

%% ===================== STEP 9: VISUAL =====================
figure;

subplot(1,2,1)
patch('Faces',tri,'Vertices',nodes,'FaceVertexCData',mu_a_true,...
'FaceColor','flat','EdgeColor','none');
axis equal; title('True μ_a'); caxis([0 0.1]); colorbar;

subplot(1,2,2)
patch('Faces',tri,'Vertices',nodes,'FaceVertexCData',mu_est,...
'FaceColor','flat','EdgeColor','none');
axis equal; title('Reconstructed μ_a (32×32)'); 
caxis([0 0.1]); colorbar;
colormap hot;