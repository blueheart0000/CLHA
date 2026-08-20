function [Best_F,Best_P,Conv] = RSAnew1_final_15(N,T,LB,UB,Dim,F_obj,pops)

LB      = ones(1,Dim).*(LB);                              % Lower limit for variables
UB      = ones(1,Dim).*(UB);                              % Upper limit for variables
Xnew    = pops;
%X=initialization(N,Dim,UB,LB); %Initialize the positions of solution
X       = pops;
Conv    = zeros(1,T);               % Convergance array
t       = 1;                         % starting iteration
Ffun    = zeros(1,size(X,1));     % (old fitness values)
for i=1:size(X,1)
    Ffun(1,i)= F_obj(X(i,:));   %Calculate the fitness values of solutions
end
[Best_F,idx] = min(Ffun);
Best_P       = X(idx,:);
%beta         = 0.5;  %%Levy飞行beta取值0.5，厚尾增加，算法跳出局部极值的能力增强

beta         = 1.5;

Xnew_1       = zeros(2,Dim);
while t < T+1  %Main loop %Update the Position of solutions
    %ES = 2 * randn * (1-(t/T));  % Probability Ratio
    for i = 1:size(X,1)
        fn = F_obj(X(i,:));   %Calculate the fitness values of solutions
        Ffun(1,i) = fn;
        if fn < Best_F
            Best_F = fn;
            Best_P = X(i,:);
        end
    end
    
    
    %% global search /(探索)
    for i =1:N
        
        if ( t<T/4 ) %%警戒巡视： X(i,:)自身引导，移动距离随机，即：自身引导，Best_P不明确。后两个查分项增加全局探索距离。
            
            K = 1:1:N;
            K(K==i)=[];
            rnd_idx = randperm(N-1,0.1*N);%%默认10
            rndi = K(rnd_idx);
            I = round(1+rand(1,1));
            SW = Best_P;
            Xnew(i,:) = X(i,:)+ Levy_2(Dim,beta) .* (SW-I.*X(i,:)) + Levy_2(Dim,beta).*( SW - I.*mean( X(rndi,:) ));% Eq(3)
            %             end
            
        elseif (t<2*T/4 && t>=T/4)%%腹部行走阶段（发现目标），受top3和0.1*N个随机元素共同引导，而非单一的Best_P。
            %L2 = exp((-rand * (t - T/4)) / (T/4));
            [~,idx3] = sort(Ffun);
            Xtop3 = X(idx3(1:3),:);
            %%取10个随机的
            K = 1:1:N;
            %ff = K == i;
            K(K==i) = [];
            moved = idx3(1,1:3); %%移除top3元素的下标
            for j = 1:size(moved,2)
                K(K==moved(1,j))=[];
            end
            rnd   = randperm(N-1-3,0.1*N);%随机取10个K中元素下标，默认10个
            rndi  = K(rnd); %取X中元素下标
            target = mean([ Xtop3; X(rndi,:)]); %%腹部行走阶段（发现目标），受top3和0.1*N个随机元素共同引导，而非单一的Best_P。
            %Xnew(i,:) = X(i,:) +  (Best_P(1,:) - X(i,:)).*L2 + (X(rndi(1),:) - X(i,:)).*Levy_2(Dim,beta);
            Xnew(i,:)  = target + ( target - X(i,:)).* Levy_2(Dim,beta);
        else  %%围捕阶段：受Best_P最优适应度值引导。
            
            K = 1:1:N;
            K(K==i)=[];
            rnd_idx = randperm(N-1,round(0.05*N));%%默认5个
            XI = K(rnd_idx);
            %Xnew(i,:)  =  Best_P(1,:) + Levy_2(Dim,beta).*(Best_P-mean(X(XI,:))) + (Best_P(1,:) - X(i,:)).*Levy_2(Dim,beta);
            
            %% 第2种方式
            Xnew_1(1,:)  =  Best_P(1,:) + Levy_2(Dim,beta) .* (Best_P - mean(X(XI,:))) + ...
                            (Best_P(1,:) - X(i,:)).*Levy_2(Dim,beta);
            %P = Alpha+(X(i,:) - mean(X(i,:)))./(Best_P(1,:) .* (UB-LB) + eps);
            Xnew_1(2,:)  =  Best_P(1,:) .* eps .* ( rand(1,Dim));
            
            Xnew_1 = max(Xnew_1,LB);
            Xnew_1 = min(Xnew_1,UB);
            
            fnews     = [ F_obj(Xnew_1(1,:)),F_obj(Xnew_1(2,:)) ];
            [~,fidx]  = min( fnews );
%           
%             fidx = round(1+rand);
            Xnew(i,:) = Xnew_1( fidx ,:);
            %             X2_new(1,:) = max(X2_new(1,:),LB);
            %             X2_new(1,:) = min(X2_new(1,:),UB);
        end
        
        %if t < 2*T/4
        Xnew(i,:) = max(Xnew(i,:),LB);
        Xnew(i,:) = min(Xnew(i,:),UB);
        %end
        
        fnew = F_obj(Xnew(i,:));
        if fnew < Ffun(1,i)
            
            X(i,:)    = Xnew(i,:);
            Ffun(1,i) = fnew;
            if fnew < Best_F
                Best_F = fnew;
                Best_P = X(i,:);
            end
        end
    end
    
%     tic;
    %% Local search(开发)
    for i = 1 : N
        %% 
        alpha = abs(rand(1,1));
        %S = 0.5 * N;%randi([0.3*N,0.4*N],1);
        Xnew_1(1,:) = X(i,:) + (alpha) .* ( LB./t + rand(1,1) .* (UB./t - LB./t));
        %X2_new      = X2(i,:)+ ( Levy(dim)) .* ( lb./log(1+t) + Levy(dim).*(ub./log(1+t)-lb./log(1+t)));
        Xnew_1(1,:) = max(Xnew_1(1,:),LB./t);
        Xnew_1(1,:) = min(Xnew_1(1,:),UB./t);
        %% 容易陷入局部极值
       
        
        %% DE 跳出局极值 
        %% rand/1
        K=1:N;
        K(K==i) = [];
        rdi = randperm(N-1,3);
        rndi = K(1,rdi);
        Xnew_1(2,:) = X(rndi(1),:) + rand(1,1) *(X(rndi(2),:) - X(rndi(3),:));
        Vt = X(i,:);
        for j = 1:Dim
            rndj = randi([1,Dim],1);
            if rand(1,1) < 0.9 || j == rndj
                Vt(1,j) = Xnew_1(2,j);
            end
        end
        Xnew_1(2,:) = Vt(1,:);
        
        Xnew_1 = max(Xnew_1,LB);
        Xnew_1 = min(Xnew_1,UB);
        
        fits = [F_obj(Xnew_1(1,:)),F_obj(Xnew_1(2,:))];
        [fit1,idx] = min(fits);

%         I = round(1+rand);
%         idx = I;
%         fit1 = F_obj(Xnew_1(idx ,:));
        if fit1 < Ffun(1,i)
            X(i,:)    = Xnew_1(idx,:);
            Ffun(1,i) = fit1;
            if fit1 < Best_F
                %fprintf('fit1====%.9f\n',fit1);
                Best_F = fit1;
                Best_P = Xnew_1(idx,:);
            end
        end
        
    end
    Conv(t) = Best_F;  %Update the convergence curve
    t = t+1;
end
%plot(1:T,F,'r-');
end

