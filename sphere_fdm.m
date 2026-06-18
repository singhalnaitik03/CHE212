clc; clear; close all;

% READ EXPERIMENTAL DATA
data    = readmatrix('sphere_clean.xlsx');
T_all_C = data(:,2);                     % col 2 only: sphere centre (°C)
t_all   = (0:length(T_all_C)-1)';        % full time axis for plotting


seg_end = length(T_all_C);
T_fit_C  = T_all_C(1:seg_end);          % used for h fitting
t_fit    = t_all(1:seg_end);

% Convert to Kelvin
T_fit    = T_fit_C + 273.15;
T_all    = T_all_C + 273.15;            % full data for final plot
T_inf    = 28.0 + 273.15;              % fixed ambient = 25°C (298.15 K)
T0       = T_fit(1);

fprintf(' EXPERIMENT \n');
fprintf('Full duration  : %d s\n',   t_all(end));
fprintf('Fit segment    : 0 to %d s\n', t_fit(end));
fprintf('T0             : %.2f C\n', T0-273.15);
fprintf('T_inf (fixed)  : %.2f C\n', T_inf-273.15);
fprintf('T at seg end   : %.2f C\n', T_fit_C(end));

% PHYSICAL PARAMETERS — Plaster of Paris
R     = 0.05;       % sphere radius (m)
k     = 0.43;       % W/m.K
alpha = 3e-7;       % m²/s

%%GRID
Nr = 30;
dr = R / (Nr-1);
r  = linspace(0, R, Nr)';

% TIME — must cover segment 1 for fitting
dt     = 0.18 * dr^2 / alpha;
t_end  = t_fit(end) + 10;
nt     = ceil(t_end / dt) + 2;
time   = (0:nt-1)' * dt;

fprintf('\n NUMERICS \n');
fprintf('dt     = %.4f s\n', dt);
fprintf('nt     = %d\n',     nt);
fprintf('Covers : 0 to %.1f s\n', time(end));

if time(end) < t_fit(end)
    error('Simulation does not cover fit segment. Increase nt.');
end

% SIMULATION FUNCTION
function T_center = run_sim(h, Nr, nt, dt, dr, r, alpha, k, T_inf, T0)
    T        = T0 * ones(Nr, 1);
    T_new    = zeros(Nr, 1);
    T_center = zeros(nt, 1);
    for n = 1:nt
        % Centre — L'Hopital
        T_new(1) = T(1) + 6*alpha*dt/dr^2 * (T(2) - T(1));
        % Internal — vectorised
        i  = (2:Nr-1)';
        ri = r(i);
        Tr = (T(i+1)-2*T(i)+T(i-1))/dr^2 ...
           + (1./(ri*dr)).*(T(i+1)-T(i-1));
        T_new(i) = T(i) + alpha*dt*Tr;
        % Surface — convective BC
        ri_s = r(Nr);
        Tr_s = 2*(T(Nr-1) - T(Nr))/dr^2;
        conv = - 2*h/(k*dr) * (T(Nr) - T_inf);

        T_new(Nr) = T(Nr) + alpha*dt * (Tr_s + conv);
        T = T_new;
        T_center(n) = T(1);
    end
end

% COARSE h SEARCH — fit against segment 1 only
% Expected h for natural convection off a 5cm sphere: 5-20 W/m²K
h_coarse    = 1:1:25;
rmse_coarse = zeros(size(h_coarse));

fprintf('\nCoarse search...\n');
for idx = 1:length(h_coarse)
    T_sim    = run_sim(h_coarse(idx), Nr, nt, dt, dr, r, alpha, k, T_inf, T0);
    T_interp = interp1(time, T_sim, t_fit, 'linear');
    rmse_coarse(idx) = sqrt(mean((T_fit - T_interp).^2));
end
[~, i_best] = min(rmse_coarse);
h_approx    = h_coarse(i_best);
fprintf('Coarse best h = %.1f,  RMSE = %.4f K\n', h_approx, rmse_coarse(i_best));

% REFINED h SEARCH
h_fine    = max(0.5, h_approx-3) : 0.2 : (h_approx+3);
rmse_fine = zeros(size(h_fine));

for idx = 1:length(h_fine)
    T_sim    = run_sim(h_fine(idx), Nr, nt, dt, dr, r, alpha, k, T_inf, T0);
    T_interp = interp1(time, T_sim, t_fit, 'linear');
    rmse_fine(idx) = sqrt(mean((T_fit - T_interp).^2));
end
[best_rmse, best_idx] = min(rmse_fine);
best_h = h_fine(best_idx);

fprintf('\n RESULT \n');
fprintf('Best h  = %.2f W/m²K\n', best_h);
fprintf('RMSE    = %.4f K\n',      best_rmse);

%FINAL SIMULATION — run long enough for full experimental duration
t_end_full  = t_all(end) + 10;
nt_full     = ceil(t_end_full / dt) + 2;
time_full   = (0:nt_full-1)' * dt;

T_center_full = run_sim(best_h, Nr, nt_full, dt, dr, r, alpha, k, T_inf, T0);

% Interpolate onto full experimental time axis
T_sim_full = interp1(time_full, T_center_full, t_all, 'linear');

% Interpolate onto fit segment only (for error plot)
T_sim_fit  = interp1(time_full, T_center_full, t_fit, 'linear');

% PLOT 1 — Full experiment + simulation
figure;
plot(t_all, T_all_C, 'ro', 'MarkerSize', 3, 'MarkerFaceColor','r', ...
    'DisplayName', 'Experiment (centre, full)');
hold on;
plot(t_all, T_sim_full - 273.15, 'b-', 'LineWidth', 2, ...
    'DisplayName', sprintf('Simulation  h = %.1f W/m²K', best_h));
xline(seg_end, 'g--', 'LineWidth', 1.2, ...
    'Label','Fit region ends','LabelVerticalAlignment','bottom', ...
    'DisplayName','Fit boundary');
yline(T_inf-273.15, 'k--', 'LineWidth', 1.2, ...
    'DisplayName', sprintf('T_{inf} = %.0f°C', T_inf-273.15));
xlabel('Time (s)');
ylabel('Centre Temperature (°C)');
title('Transient Cooling of POP Sphere — Simulation vs Experiment');
legend('Location','northeast');
grid on;

% PLOT 2 — RMSE vs h (fine search)
figure;
plot(h_fine, rmse_fine, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 5);
xline(best_h, 'r--', 'LineWidth', 1.5, ...
    'Label', sprintf('h* = %.1f', best_h), ...
    'LabelVerticalAlignment','bottom');
xlabel('h  (W/m²·K)');
ylabel('RMSE  (K)');
title('RMSE vs h  —  fitted on segment 1 only');
grid on;




Bi  = best_h * R / k;
tau = R^2 / (pi^2 * alpha);
fprintf('\n=== DIAGNOSTICS ===\n');
fprintf('Biot number Bi = %.4f\n', Bi);
if Bi < 0.1
    fprintf('Bi < 0.1 → lumped model also valid\n');
else
    fprintf('Bi > 0.1 → FDM captures internal gradients correctly\n');
end
fprintf('Thermal time constant ~ %.0f s\n', tau);
