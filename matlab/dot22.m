clc;
clear;
close all;

%% ==========================================================
% STEP 1: DEFINE SINGLE OBJECT (CIRCULAR DOMAIN)
% ==========================================================

radius = 25; % mm
num_sensors = 16;

figure('Color','w');
theta_circle = linspace(0,2*pi,200);
plot(radius*cos(theta_circle), radius*sin(theta_circle),'k','LineWidth',2);
hold on;
title('Step 1: Object Placement (Circular Domain)');
axis equal; grid on;

%% ==========================================================
% STEP 2: SENSOR ARRANGEMENT
% ==========================================================

theta = linspace(0, 2*pi, num_sensors + 1)';
theta(end) = [];

boundary_nodes = [radius*cos(theta), radius*sin(theta)];

% Define SOURCE and DETECTORS
source_node = boundary_nodes(1,:);        % First node = SOURCE
detector_nodes = boundary_nodes(2:end,:); % Remaining = DETECTORS

% Plot sensors
plot(source_node(1),source_node(2),'r*','MarkerSize',12,'LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');

legend('Object Boundary','Source','Detectors');
pause(1);

%% ==========================================================
% STEP 3: MESH GENERATION (DELAUNAY TRIANGULATION)
% ==========================================================

[X, Y] = meshgrid(linspace(-radius, radius, 20));
internal_pts = [X(:), Y(:)];

% Keep only points inside circle
internal_pts = internal_pts(sqrt(sum(internal_pts.^2,2)) < radius*0.95,:);

all_nodes = [boundary_nodes; internal_pts];

dt = delaunayTriangulation(all_nodes);

figure('Color','w');
triplot(dt,'Color',[0.8 0.8 0.8]);
hold on;
plot(source_node(1),source_node(2),'r*','MarkerSize',12,'LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');
title('Step 3: Delaunay Triangulation with Source & Detectors');
axis equal; grid on;

%% ==========================================================
% STEP 4: CENTROID CALCULATION
% ==========================================================

tri_idx = dt.ConnectivityList;
pts = dt.Points;
num_tri = size(tri_idx,1);
centroids = zeros(num_tri,2);

for i = 1:num_tri
    vertices = pts(tri_idx(i,:),:);
    centroids(i,:) = mean(vertices);
end

figure('Color','w');
triplot(dt,'Color',[0.9 0.9 0.9]); hold on;
plot(centroids(:,1),centroids(:,2),'r.','MarkerSize',5);
plot(source_node(1),source_node(2),'k*','MarkerSize',12,'LineWidth',2);
title('Step 4: Triangle Centroids');
axis equal; grid on;

%% ==========================================================
% STEP 5: TARGET / INCLUSION IDENTIFICATION
% ==========================================================

target_center = [12, 10];
target_radius = 8;

dist_to_target = sqrt(sum((centroids - target_center).^2,2));
inclusion_idx = find(dist_to_target < target_radius);

figure('Color','w');
triplot(dt,'Color',[0.9 0.9 0.9]); hold on;

% Fill absorber triangles
for k = 1:length(inclusion_idx)
    v = tri_idx(inclusion_idx(k),:);
    fill(pts(v,1), pts(v,2), 'r', 'EdgeColor','none');
end

plot(target_center(1),target_center(2),'ko','LineWidth',2);
plot(source_node(1),source_node(2),'r*','MarkerSize',12,'LineWidth',2);
plot(detector_nodes(:,1),detector_nodes(:,2),'bo','MarkerFaceColor','b');

title('Step 5: Target Area Detection');
axis equal; grid on;

