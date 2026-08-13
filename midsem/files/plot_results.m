%% plot_results.m
% Plots the four panels: true μa, LSQ, LSQ+GA, LSQ+GA+Filter
% Matches layout of Figures 4-8 in the paper.

function plot_results(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh, cfg, phantomID)

    mu_a_true = phantom.mu_a_true;
    R         = mesh.R;

    titles = { ...
        sprintf('(a) True \\mu_a'), ...
        sprintf('(b) Least-Squares only'), ...
        sprintf('(c) LSQ + GA (proposed)'), ...
        sprintf('(d) + \\alpha-trimmed filter') };
    maps   = {mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final};

    % Shared colour axis
    cmax = max(mu_a_true) * 1.05;
    cmin = 0;

    fig = figure('Name', sprintf('DOT Reconstruction – %s', phantomID), ...
                 'Position', [100 100 1200 280]);

    for k = 1:4
        ax = subplot(1,4,k);
        mu = maps{k};

        % Plot element patches (coloured by μa value)
        patch('Faces', mesh.tri, ...
              'Vertices', mesh.nodes, ...
              'FaceVertexCData', mu, ...
              'FaceColor','flat','EdgeColor','none');
        colormap(ax, jet);
        clim([cmin cmax]);
        colorbar;
        axis equal tight;
        xlim([-R R]); ylim([-R R]);
        title(titles{k}, 'FontSize', 9);
        xlabel('x (mm)'); ylabel('y (mm)');

        % Draw domain circle
        hold on;
        theta = linspace(0,2*pi,200);
        plot(R*cos(theta), R*sin(theta), 'k-', 'LineWidth', 1);

        % Mark sources (▲) and detectors (●)
        if k == 1
            plot(mesh.src(:,1), mesh.src(:,2), 'w^', ...
                 'MarkerSize',5, 'MarkerFaceColor','w');
            plot(mesh.det(:,1), mesh.det(:,2), 'wo', ...
                 'MarkerSize',4, 'MarkerFaceColor','w');
        end
    end

    sgtitle(sprintf('CW-DOT Hybrid Reconstruction – Phantom %s', phantomID), ...
            'FontSize', 11, 'FontWeight','bold');

    % Save figure
    if ~exist('results','dir'), mkdir('results'); end
    saveas(fig, sprintf('results/recon_%s.png', phantomID));
    saveas(fig, sprintf('results/recon_%s.fig', phantomID));
    fprintf('   Figures saved to results/recon_%s.{png,fig}\n', phantomID);
end
