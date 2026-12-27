function trainPair(T,epochs,batch,folder)
% CPU fallback is used only on GPU memory errors.
if ~isfolder(folder), mkdir(folder); end
X=zeros(128,128,3,height(T),'uint8'); G=false(128,128,1,height(T));
for i=1:height(T)
    X(:,:,:,i)=imread("data/"+T.ID(i)+".png");
    G(:,:,1,i)=imread("data/"+T.ID(i)+"_segmentation.png")>0;
end
useGPU=canUseGPU;
for k=2:3
    if k==3
        for i=1:height(T), X(:,:,:,i)=enhance(X(:,:,:,i)); end
    end
    while true
        try
            fitOne(X,G,T,epochs,batch,useGPU,folder,k); break
        catch err
            msg=lower(string(err.message)+" "+string(err.identifier));
            if ~useGPU || ~any(contains(msg,["out of memory","outofmemory","alloc_failed","insufficient memory"]))
                rethrow(err)
            end
            if batch>1, batch=1; else, useGPU=false; end
            warning('Retrying model M%d. Batch %d, GPU %d',k,batch,useGPU);
        end
    end
end
end
function fitOne(X,G,T,E,b,gpu,folder,k)
rng(2026); net=buildNet(); avg=[]; sq=[]; step=0; best=-Inf;
tr=find(T.Set=="train"); va=find(T.Set=="val"); H=zeros(E,4);
for e=1:E
    timer=tic; order=tr(randperm(numel(tr))); total=0;
    for j=1:b:numel(tr)
        ids=order(j:min(j+b-1,end));
        x=pack(X(:,:,:,ids),255,gpu); y=pack(G(:,:,:,ids),1,gpu);
        [loss,grad,state]=dlfeval(@objective,net,x,y);
        net.State=state; step=step+1;
        [net,avg,sq]=adamupdate(net,grad,avg,sq,step,.001);
        total=total+numel(ids)*double(cpuData(loss));
    end
    D=zeros(numel(va),1);
    for j=1:numel(va)
        id=va(j); pred=cpuData(predict(net,pack(X(:,:,:,id),255,gpu)))>.5;
        g=G(:,:,1,id); D(j)=2*nnz(pred&g)/(nnz(pred)+nnz(g));
    end
    H(e,:)=[e,total/numel(tr),mean(D),toc(timer)];
    fprintf('M%d epoch %d loss %.4f val Dice %.4f %.1fs\n',k,H(e,:));
    if mean(D)>best
        best=mean(D); epoch=e;
        model=dlupdate(@toHost,net);
        state=model.State;
        for s=1:height(state), state.Value{s}=toHost(state.Value{s}); end
        model.State=state;
        save(fullfile(folder,"M"+k+".mat"),'model','epoch','best','gpu','b');
    end
    writetable(array2table(H(1:e,:),VariableNames={'Epoch','Loss','ValDice','Seconds'}), ...
        fullfile(folder,"history"+k+".csv"));
end
end
function x=toHost(x)
if isa(x,'dlarray')
    if isa(extractdata(x),'gpuArray'), x=gather(x); end
elseif isa(x,'gpuArray'), x=gather(x); end
end
function x=cpuData(x)
x=toHost(extractdata(x));
end
function x=pack(x,d,gpu)
x=single(x)/d; if gpu, x=gpuArray(x); end
x=dlarray(x,'SSCB');
end
function [L,grad,state]=objective(net,x,g)
[p,state]=forward(net,x); eps0=1e-7;
bce=-mean(g.*log(p+eps0)+(1-g).*log(1-p+eps0),'all');
dice=(2*sum(p.*g,[1 2])+1)./(sum(p+g,[1 2])+1);
L=bce+1-mean(dice,'all'); grad=dlgradient(L,net.Learnables);
end
