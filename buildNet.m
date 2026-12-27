function net = buildNet(file)
% Same graph for fresh training and inference with folded batch norm.
if nargin>0, W=load(file); else, W=[]; end
net=dlnetwork;
net=addLayers(net,imageInputLayer([128 128 3],Normalization="none",Name="rgb"));
last="rgb"; filters=[16 32 64 128 64 32 16 1];
for k=1:8
    if k>=5 && k<=7
        up="up"+k; join="join"+k;
        net=addLayers(net,resize2dLayer(Scale=[2 2],Method="nearest",Name=up));
        net=connectLayers(net,last,up);
        net=addLayers(net,depthConcatenationLayer(2,Name=join));
        net=connectLayers(net,up,join+"/in1");
        net=connectLayers(net,"relu"+(8-k),join+"/in2");
        last=join;
    end
    cv="conv"+k;
    L=convolution2dLayer(3-2*(k==8),filters(k),Padding="same",Name=cv);
    if ~isempty(W)
        L.Weights=W.("W"+k); L.Bias=reshape(W.("B"+k),1,1,[]);
    elseif k<8
        L.BiasLearnRateFactor=0;
    end
    seq=L;
    if k<8
        if isempty(W), seq=[seq; batchNormalizationLayer(Name="bn"+k)]; end
        seq=[seq; reluLayer(Name="relu"+k)];
        if k<=3, seq=[seq; maxPooling2dLayer(2,Stride=2,Name="pool"+k)]; end
    else
        seq=[seq; sigmoidLayer(Name="prob")];
    end
    net=addLayers(net,seq);
    net=connectLayers(net,last,cv);
    last=string(seq(end).Name);
end
net=initialize(net);
end
