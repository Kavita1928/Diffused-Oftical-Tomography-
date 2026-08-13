
clc;
clear;
close all;

%% ==========================================================
% STEP 1: CREATE OBJECT GEOMETRY
% ==========================================================

disp('Step 1: Creating circular object...');

R = 1;                 % radius of object
numPts = 400;          % interior random points

theta = 2*pi*rand(numPts,1);
r = R*sqrt(rand(numPts,1));

x = r.*cos(theta);
y = r.*sin(theta);

% Add boundary points
theta_b = linspace(0,2*pi,120)';
xb = R*cos(theta_b);
yb = R*sin(theta_b);

x = [x; xb];
y = [y; yb];

disp('Geometry created.');

figure;
scatter(x,y,'.');
axis equal;
title('Generated Points');


%% ==========================================================
% STEP 2: DELAUNAY TRIANGULATION
% ==========================================================

disp('Step 2: Performing Delaunay triangulation...');

DT = delaunayTriangulation(x,y);
tri = DT.ConnectivityList;
nodes = DT.Points;

figure;
triplot(tri,nodes(:,1),nodes(:,2));
axis equal;
title('Delaunay Mesh');

disp(['Total Nodes: ', num2str(size(nodes,1))]);
disp(['Total Elements: ', num2str(size(tri,1))]);


%% ==========================================================
% STEP 3: DEFINE PHYSICAL PARAMETERS
% ==========================================================

disp('Step 3: Defining diffusion parameters...');

D = 0.01;          % diffusion coefficient
mu_a = 0.05;       % absorption coefficient

T = 1;             % total simulation time
Nt = 200;          % number of time steps
dt = T/Nt;

disp(['Time step dt = ', num2str(dt)]);


%% ==========================================================
% STEP 4: ASSEMBLE FEM MATRICES
% ==========================================================

disp('Step 4: Assembling FEM matrices...');

Nnodes = size(nodes,1);
Nelem  = size(tri,1);

K = sparse(Nnodes,Nnodes);   % stiffness matrix
M = sparse(Nnodes,Nnodes);   % mass matrix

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
    
    Ke = D * A * (B*B');
    Me = A/12 * [2 1 1; 1 2 1; 1 1 2];
    
    K(n,n) = K(n,n) + Ke;
    M(n,n) = M(n,n) + Me;
end

disp('Matrices assembled.');


%% ==========================================================
% STEP 5: INITIAL CONDITION
% ==========================================================

disp('Step 5: Applying initial condition...');

u = zeros(Nnodes,Nt);

% Gaussian initial condition centered at origin
u(:,1) = exp(-10*(nodes(:,1).^2 + nodes(:,2).^2));

figure;
trisurf(tri,nodes(:,1),nodes(:,2),u(:,1),'EdgeColor','none');
view(2);
axis equal;
colorbar;
title('Initial Condition');


%% ==========================================================
% STEP 6: SOURCE TERM
% ==========================================================

disp('Step 6: Defining source term...');

F = zeros(Nnodes,1);

% Pulse at center node
[~,sourceNode] = min(nodes(:,1).^2 + nodes(:,2).^2);
F(sourceNode) = 1;


%% ==========================================================
% STEP 7: APPLY BOUNDARY CONDITIONS
% ==========================================================

disp('Step 7: Applying zero Dirichlet boundary condition...');

boundaryNodes = unique(DT.freeBoundary);

for i = 1:length(boundaryNodes)
    idx = boundaryNodes(i);
    
    K(idx,:) = 0;
    K(:,idx) = 0;
    K(idx,idx) = 1;
    
    M(idx,:) = 0;
    M(:,idx) = 0;
    M(idx,idx) = 1;
end


%% ==========================================================
% STEP 8: TIME STEPPING (FORWARD EULER)
% ==========================================================

disp('Step 8: Solving time-dependent diffusion...');

Minv = inv(M);   % for simplicity (small mesh)

for n = 1:Nt-1
    
    u(:,n+1) = u(:,n) + dt * ...
        ( Minv * (-K*u(:,n) - mu_a*M*u(:,n) + F) );
    
    if mod(n,20)==0
        disp(['Time step completed: ', num2str(n)]);
    end
end

disp('Time integration complete.');


%% ==========================================================
% STEP 9: VISUALIZATION / ANIMATION
% ==========================================================

disp('Step 9: Displaying diffusion animation...');

figure;
for n = 1:5:Nt
    
    trisurf(tri,nodes(:,1),nodes(:,2),u(:,n),'EdgeColor','none');
    view(2);
    axis equal;
    colorbar;
    title(['Diffusion at time = ', num2str(n*dt)]);
    caxis([0 1]);
    drawnow;
end

disp('Simulation finished successfully.');
