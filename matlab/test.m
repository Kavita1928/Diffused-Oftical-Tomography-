% DOT Reconstruction: FEM Mesh & Centroid Measurement
% Based on Patra & Dutta (2015) and Hoshi & Yamada (2016)
%using namespace std; % Stylistic preference for structural logic

%% Step 1: Geometry and Sensor Arrangement
radius = 25; % mm [cite: 902]
num_sensors = 16; 
theta = linspace(0, 2*pi, num_sensors + 1)';
theta(end) = [];
boundary_nodes = [radius*cos(theta), radius*sin(theta)];

%% Step 2: Mesh Generation (Delaunay Triangulation)

% Dividing area into ~300 triangular finite elements 
[X, Y] = meshgrid(linspace(-radius, radius, 20));
internal_pts = [X(:), Y(:)];
% Keep only points inside the circle
internal_pts = internal_pts(sqrt(sum(internal_pts.^2, 2)) < radius * 0.9, :);
all_nodes = [boundary_nodes; internal_pts];
dt = delaunayTriangulation(all_nodes);

%% Step 3: Centroid Calculation Function & Execution

tri_idx = dt.ConnectivityList;
pts = dt.Points;
num_tri = size(tri_idx, 1);
centroids = zeros(num_tri, 2);

for i = 1:num_tri
    % Formula: (x1+x2+x3)/3, (y1+y2+y3)/3
    vertices = pts(tri_idx(i, :), :);
    centroids(i, :) = mean(vertices); 
end

%% Step 4: Large Target Area Identification

% Defining a target area at distance 'r' from center [cite: 940]
target_center = [12, 10]; 
target_radius = 8; % "Bigger" than individual mesh elements
dist_to_target = sqrt(sum((centroids - target_center).^2, 2));
inclusion_idx = find(dist_to_target < target_radius);

%% Visualization: Step-by-Step Figures
figure('Color', 'w', 'Position', [100, 100, 1000, 400]);

% Figure A: Mesh & Sensors
subplot(1,3,1);
triplot(dt, 'Color', [0.8 0.8 0.8]); hold on;
plot(boundary_nodes(:,1), boundary_nodes(:,2), 'bo', 'MarkerFaceColor', 'b');
title('Step 1-2: FEM Mesh & Sensors');
axis equal; grid on;

% Figure B: Centroid Measurements
subplot(1,3,2);
triplot(dt, 'Color', [0.9 0.9 0.9]); hold on;
plot(centroids(:,1), centroids(:,2), 'r.', 'MarkerSize', 4);
title('Step 3: Centroid Mapping');
axis equal; grid on;

% Figure C: Reconstructed Large Target
subplot(1,3,3);
triplot(dt, 'Color', [0.9 0.9 0.9]); hold on;
% Fill triangles belonging to the absorber
for k = 1:length(inclusion_idx)
    v = tri_idx(inclusion_idx(k), :);
    fill(pts(v,1), pts(v,2), 'r', 'EdgeColor', 'none');
end
plot(target_center(1), target_center(2), 'ko', 'LineWidth', 2);
title('Step 4: Target Area Detection');
axis equal; grid on;