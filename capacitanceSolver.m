function results = capacitanceSolver(N, flag, w, V0)

    eps0 = 8.8541878188e-12;
    
    % Prevent accidental memory issues
    if flag ~= 2 && N > 256
        error("Switch to method 2 or reduce N!")
    end
    
    % Coordinates of all segments
    [I, J] = ndgrid(1:N, 1:N);
    
    % Fold matrix horizontally
    A = min(I, flipud(I));
    
    % Fold matrix vertically
    B = min(J, fliplr(J));
    
    % Diagonal fold
    C = min(A, B);
    D = max(A, B);
    
    % Number of unique segments after eightfold symmetry
    M = ceil(N/2);
    k = M*(M+1)/2;
    
    % Generate symmetric representatives of each segment and map them to the
    % original
    [representatives, ~, map] = unique([C(:), D(:)], "rows");
    
    % Reshape map back to N x N
    reshape(map, N, N);
    
    % Linear transformation for mapping symmetric densities onto full plate
    R = sparse(1:N^2, map, 1, N^2, k);
    
    
    % Reduced potential matrix
    if flag ~= 2
        Pr = zeros(k, k);
    end
    
    % Height of each segment
    h = w/N
    
    % Area of each segment
    dA = h^2
    
    % Number of symmetric segments
    multiplicity = sum(R,1).';
    
    % Unique distances
    L = zeros(N, N);
    
    % Start timer for building potential coefficient matrix
    assembly_timer = tic;
    
    % Lookup table used
    if flag == 1 || flag == 2
    
        % Loop over all distances
        for a = 1:N   
            for j = a:N
                
                % Relative displacement calculation
                dx = a - 1;
                dy = j - 1;
        
                % Euclidean distance between two segments
                r = h * sqrt(dx^2 + dy^2);
        
                % Calculate potential coefficient
                if r == 0
                    p = h * log(1 + sqrt(2)) / (pi*eps0);
                else
                    p = dA / (4*pi*eps0*r);
                end
        
                % Store potential coefficients in lookup table exploiting
                % rotational symmetry
                L(a,j) = p;
                L(j,a) = p;
                
            end
        end
        
        if flag == 1
    
            % For all representatives
            for a = 1:k
            
                % Location of each representative
                x = representatives(a,1);
                y = representatives(a,2);
            
                % For all segments
                for j = 1:N^2
            
                    % Location of each segment
                    xs = I(j);
                    ys = J(j);
            
                    % Displacement
                    dx = abs(x-xs);
                    dy = abs(y-ys);
        
                    % Potential from this displacement
                    p = L(dx+1, dy+1);
        
                    % Select charge density from map
                    b = map(j);
        
                    % Accumulate coefficient
                    Pr(a,b) = Pr(a,b) + p;
                
                end
            
            end
        end
            
    end
    
    % No lookup table used
    if flag == 0
    
        % Loop over every unique segment
        for a = 1:k
        
            % Location of test segment
            x = representatives(a,1);
            y = representatives(a,2);
        
            % Loop over every source segment
            for j = 1:N^2
        
                % Source coordinates
                xs = I(j);
                ys = J(j);
        
                % Euclidean distance
                r = h * sqrt((x-xs)^2 + (y-ys)^2);
        
                % Compute coefficient
                if r == 0
                    p = h * log(1 + sqrt(2)) / (pi*eps0);
                else
                    p = dA / (4*pi*eps0*r);
                end
        
                % Select charge density from map
                b = map(j);
        
                % Accumulate coefficient
                Pr(a,b) = Pr(a,b) + p;
        
            end
        
        end
    end
    
    
    % End assembly timer
    t_assembly = toc(assembly_timer);
    
    
    if flag ~= 2
        % Size of coefficient matrix
        info = whos('Pr');
        matrix_bytes = info.bytes;
    end
    
    % Start timer for capacitance solve
    solve_timer = tic;
    
    % Reduced voltage matrix
    Vr = V0 * ones(k, 1);
    
    if flag ~= 2
    
        sigma_r = Pr \ Vr;
    
    end
    
    if flag == 2
    
        % Construct the generating kernel of the BCCB embedding
        BCCB = [L, zeros(N,1), L(:, N:-1:2)];
        BCCB = [BCCB; zeros(1,2*N); BCCB(N:-1:2,:)];
    
        % Precompute the eigenvalues of the BCCB matrix
        L_hat = fft2(BCCB);
    
        % Index of representatives
        idx = sub2ind([N,N], representatives(:,1), representatives(:,2));
    
        % FFT function for matrix multiplication acceleration
        fft_mult = @(x) fft_mvm(x, L_hat, N, R, idx);
    
        % Solve linear system with GMRES
        [sigma_r, solver_flag, relres, iter] = gmres(fft_mult, Vr, 30, 1e-8, 100);
    
        % Interaction operator storage
        info = whos('L_hat');
        matrix_bytes = info.bytes;
    
    end
    
    % Compute Capacitance
    Q = h^2 * (multiplicity.' * sigma_r);
    
    cap = Q / V0;
    
    % End solve timer
    t_solve = toc(solve_timer);
    
    sigma = reshape(R*sigma_r, N, N);

    results.N = N;
    results.method = flag;
    results.panels = N^2;
    results.unknowns = k;

    results.capacitance = cap;
    results.assembly_time = t_assembly;
    results.solve_time = t_solve;
    results.total_time = t_assembly + t_solve;
    results.matrix_bytes = matrix_bytes;
    results.sigma = sigma;

    if flag == 2
        results.relres = relres;
        results.iterations = (iter(1)-1)*30 + iter(2);
        results.solver_flag = solver_flag;
    else
        results.relres = NaN;
        results.iterations = NaN;
        results.solver_flag = NaN;
    end
end

function y = fft_mvm(s, L_hat, N, R, idx)

    S = reshape(R*s, N, N);

    % Compute the eigenvalues of the charge density matrix
    S_hat = fft2(S, 2*N, 2*N);

    % Multiply lookup table by charge density matrix
    Y = real(ifft2(L_hat .* S_hat));

    % Take first N values
    Y = Y(1:N, 1:N);

    % Convert to column vector
    y = Y(idx);

end

