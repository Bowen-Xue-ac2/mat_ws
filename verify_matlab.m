function verify_matlab(inputDir, outputDir)
%VERIFY_MATLAB Recreate the published real-data check with MathWorks GMM APIs.
arguments
    inputDir (1,1) string = fullfile(fileparts(mfilename("fullpath")), "results")
    outputDir (1,1) string = inputDir
end

s = load(fullfile(inputDir, "matlab_parity_input.mat"));
kind = strtrim(string(s.covariance_type));
assert(kind == "full", "The published all-customer verification uses full covariance.")
covariance = permute(s.covariances, [2, 3, 1]);
initial = struct("mu", s.means, "Sigma", covariance, "ComponentProportion", s.weights);
mixture = gmdistribution(initial.mu, initial.Sigma, initial.ComponentProportion);
p = posterior(mixture, s.X);
logDensity = log(pdf(mixture, s.X));
[~, labels] = max(p, [], 2);
[~, referenceLabels] = max(s.reference_posterior, [], 2);
[customers, features] = size(s.X);
components = numel(s.weights);
parameterCount = components * (features + features * (features + 1) / 2) + components - 1;
aic = 2 * parameterCount - 2 * sum(logDensity);
bic = log(customers) * parameterCount - 2 * sum(logDensity);

result = struct("release", version("-release"), "toolbox", "Statistics and Machine Learning Toolbox", ...
    "customers", customers, "components", components, "covariance_type", kind, ...
    "maximum_posterior_delta", max(abs(p - s.reference_posterior), [], "all"), ...
    "maximum_log_density_delta", max(abs(logDensity - s.reference_density(:))), ...
    "maximum_sum_to_one_error", max(abs(sum(p, 2) - 1)), ...
    "label_mismatches", nnz(labels ~= referenceLabels), ...
    "bic_delta", abs(bic - s.reference_bic), "aic_delta", abs(aic - s.reference_aic));
assert(result.maximum_posterior_delta < 1e-8 && result.maximum_log_density_delta < 1e-8)
assert(result.label_mismatches == 0 && max([result.bic_delta, result.aic_delta]) < 1e-7)

refitted = fitgmdist(s.X, components, "Start", initial, ...
    "CovarianceType", "full", "RegularizationValue", s.regularization, ...
    "Options", statset("MaxIter", 500, "TolFun", 1e-4));
assert(refitted.Converged)
result.matlab_refit_iterations = refitted.NumIterations;
result.matlab_refit_mean_loglikelihood = -refitted.NegativeLogLikelihood / customers;
result.reference_mean_loglikelihood = mean(s.reference_density);
assert(abs(result.matlab_refit_mean_loglikelihood - result.reference_mean_loglikelihood) < 1e-3)

file = fopen(fullfile(outputDir, "matlab_validation.json"), "w", "n", "UTF-8");
assert(file >= 0)
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file, "%s\n", jsonencode(result, PrettyPrint=true));
disp(result)
end
