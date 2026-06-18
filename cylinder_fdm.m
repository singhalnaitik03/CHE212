clc; clear; close all;

% READ EXPERIMENTAL DATA
data    = readmatrix('cylinder_clean.xlsx');

T_all_C = data(:,2);                 
t_all   = (0:length(T_all_C)-1)';

seg_end = length(T_all_C);
T_fit_C = T_all_C(1:seg_end);
t_fit   = t_all(1:seg_end);

% Convert to Kelvin
T_fit = T_fit_C + 273.15;
T_all = T_all_C + 273.15;

T_inf = 28 + 273.15;
T0    = T_fit(1);

% PHYSICAL PARAMETERS
R     = 0.03;     
k     = 0.43;       
alpha = 3e-7;     

% GRID
Nr = 30;
dr = R / (Nr-1);
r  = linspace(0, R, Nr)';

% TIME
dt    = 0.18 * dr^2 / alpha;
t_end = t_fit(end) + 10;

nt   = ceil(t_end/dt) + 2;
time = (0:nt-1)' * dt;

% SIMULATION FUNCTION (CYLINDER)
function T_center = run_sim(h, Nr, nt, dt, dr, r, alpha, k, T_inf, T0)

    T        = T0 * ones(Nr,1);
    T_new    = zeros(Nr,1);
    T_center = zeros(nt,1);

    for n = 1:nt

        % Center node (cylinder)
        T_new(1) = T(1) + 4*alpha*dt/dr^2 * (T(2) - T(1));

        % Interior nodes
        i  = (2:Nr-1)';
        ri = r(i);

        Tr = (T(i+1)-2*T(i)+T(i-1))/dr^2 ...
           + (1./(ri*dr)).*(T(i+1)-T(i-1));

        T_new(i) = T(i) + alpha*dt*Tr;

        % Surface node 
        T_new(Nr) = T(Nr) + alpha*dt * (2*(T(Nr-1)-T(Nr))/dr^2 - 2*h/(k*dr)*(T(Nr)-T_inf) );

        % Update
        T = T_new;

        % Store center temperature
        T_center(n) = T(1);
    end
end

% COARSE SEARCH FOR h
h_coarse = 1:1:25;
rmse_coarse = zeros(size(h_coarse));

for idx = 1:length(h_coarse)

    T_sim = run_sim(h_coarse(idx), Nr, nt, dt, dr, r, alpha, k, T_inf, T0);

    T_interp = interp1(time, T_sim, t_fit, 'linear');

    rmse_coarse(idx) = sqrt(mean((T_fit - T_interp).^2));
end

[~, i_best] = min(rmse_coarse);
h_approx = h_coarse(i_best);

fprintf('Coarse best h = %.2f\n', h_approx);

% FINE SEARCH
h_fine = max(0.5, h_approx-3):0.2:(h_approx+3);
rmse_fine = zeros(size(h_fine));

for idx = 1:length(h_fine)

    T_sim = run_sim(h_fine(idx), Nr, nt, dt, dr, r, alpha, k, T_inf, T0);

    T_interp = interp1(time, T_sim, t_fit, 'linear');

    rmse_fine(idx) = sqrt(mean((T_fit - T_interp).^2));
end

[best_rmse, best_idx] = min(rmse_fine);
best_h = h_fine(best_idx);

fprintf('\nBest h = %.2f W/m^2K\n', best_h);
fprintf('RMSE   = %.4f K\n', best_rmse);

% FINAL SIMULATION
t_end_full = t_all(end) + 10;
nt_full    = ceil(t_end_full/dt) + 2;
time_full  = (0:nt_full-1)' * dt;

T_center_full = run_sim(best_h, Nr, nt_full, dt, dr, r, alpha, k, T_inf, T0);

T_sim_full = interp1(time_full, T_center_full, t_all, 'linear');

% PLOT: experiment vs simulation
figure;
plot(t_all, T_all_C, 'ro', 'MarkerSize', 3, 'MarkerFaceColor','r');
hold on;
plot(t_all, T_sim_full - 273.15, 'b-', 'LineWidth', 2);

xlabel('Time (s)');
ylabel('Temperature (°C)');
title('Cylinder Cooling: Experiment vs Simulation');
legend('Experiment','Simulation');
grid on;

% RMSE vs h plot
figure;
plot(h_fine, rmse_fine, 'b-o');
xlabel('h (W/m^2K)');
ylabel('RMSE');
title('RMSE vs h');
grid on;

% Diagnostics
Bi = best_h * R / k;
fprintf('\nBiot number = %.4f\n', Bi);

if Bi < 0.1
    fprintf('Lumped system valid\n');
else
    fprintf('Internal gradients important\n');
end
