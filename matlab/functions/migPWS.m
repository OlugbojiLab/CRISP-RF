function [pws, dm, fm] = migPWS(d, df, t, rayP)
% GJI panel (e): "migrated and phase-weighted stack" (GJI code, sparse_inverse_radon_data.m with migration = 1):
% raw (d) and filtered (df) RFs (np x nt) are moveout-corrected to zero slowness with migrateAndStackRF, using the
% GJI reference model (a0_setupparameters: H [31 34 0], Vp [6.4 8.1 8.0], Vs [3.85 4.5 4.3], target 2; q = 100.7),
% then pws_stack(raw_migrated, filtered_migrated). Output time axis is intercept time tau.
H = [31 34 0]; Vp = [6.4 8.1 8.0]; Vs = [3.85 4.5 4.3];
[~, dm] = migrateAndStackRF(d,  t, rayP, H, Vp, Vs, 2);
[~, fm] = migrateAndStackRF(df, t, rayP, H, Vp, Vs, 2);
pws = pws_stack(dm, fm);
end
