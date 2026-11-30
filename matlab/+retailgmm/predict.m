function [labels, posterior, logDensity] = predict(model, X)
%PREDICT Return 1-based component labels, posterior probabilities and log density.

arguments
    model (1,1) struct
    X {mustBeNumeric, mustBeReal, mustBeFinite}
end

if ~ismatrix(X) || issparse(X) || isempty(X)
    error("retailgmm:InvalidPredictionData", "X must be a nonempty dense matrix.");
end
model = validateModel(model, size(X, 2));
[posterior, logDensity] = eStep(model, double(X));
[~, labels] = max(posterior, [], 2);
end
