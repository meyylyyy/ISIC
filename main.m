function main(mode)
% main | main check | main evaluate | main quick | main train | main local
if nargin==0, mode="demo"; end
mode=string(mode);
root=fileparts(mfilename('fullpath')); prev=pwd; guard=onCleanup(@()cd(prev)); cd(root);
T=readtable('split.csv',TextType='string');
assert(height(T)==500 && numel(unique(T.ID))==500 && nnz(T.Set=="test")==75);
if mode=="review"
    reviewResults(T(T.Set=="test",:)); return
end
for name=["dlnetwork","imfill","resize2dLayer","medfilt2"]
    assert(~isempty(which(name)),"Missing: "+name+". Check Deep Learning Toolbox and Image Processing Toolbox.");
end
disp("MATLAB "+string(version)+" | canUseGPU="+string(canUseGPU))
if mode=="quick"
    U=[T(1:16,:);T(351:354,:)]; trainPair(U,1,2,"quick"); return
elseif mode=="train"
    trainPair(T,30,2,"retrained"); mode="retest";
end
if mode=="retest"
    A=load('retrained/M2.mat','model'); B=load('retrained/M3.mat','model');
    A=A.model; B=B.model; dest="results_retrained";
elseif any(mode==["local","localtest"])
    A=load('trained/M2.mat','model'); B=load('trained/M3.mat','model');
    A=A.model; B=B.model; dest="results_local";
else
    A=buildNet('ref/M2.mat'); B=buildNet('ref/M3.mat'); dest="results_import";
    C=load('ref/check.mat');
    [~,v,~,p,q]=lesionSegment(C.X,A,B);
    err=[max(abs(double(v)-double(C.V)),[],'all'),max(abs(p-C.P),[],'all'),max(abs(q-C.Q),[],'all')];
    fprintf('Max abs error: input %.3g, M2 %.3g, M3 %.3g\n',err);
    assert(err(1)==0 && all(err(2:3)<1e-3),'Import mismatch. Use main review to see saved masks.');
end
U=T(T.Set=="test",:);
switch mode
    case "check"
        assert(~any(cleanMask(false(128)),'all'));
        for i=1:height(T)
            id=T.ID(i);
            assert(isequal(size(imread("data/"+id+".png")),[128 128 3]));
            g=imread("data/"+id+"_segmentation.png")>0;
            assert(isequal(size(g),[128 128]) && any(g,'all') && ~all(g,'all'));
        end
        disp('500 pairs OK');
    case {"evaluate","localtest","retest"}
        evaluateAll(U,A,B,dest);
    case {"demo","local"}
        [i,ok]=listdlg('ListString',cellstr(["Chọn ảnh ngoài...";U.ID]), ...
            'SelectionMode','single','ListSize',[310 350],'InitialValue',2,'PromptString','Chọn ảnh để phân đoạn');
        if ~ok, return; end
        if i==1
            [f,d]=uigetfile({'*.jpg;*.jpeg;*.png;*.bmp','Image'}); if isequal(f,0),return;end
            [x,map]=imread(fullfile(d,f)); if ~isempty(map),x=ind2rgb(x,map);end
            if size(x,3)==1,x=repmat(x,1,1,3);end
            x=imresize(im2uint8(x(:,:,1:3)),[128 128]); g=[]; id="external";
        else
            id=U.ID(i-1); [x,g]=getPair(id);
        end
        [M,v,S]=lesionSegment(x,A,B); disp(S);
        fig=showCase(x,g,M,v,id+" / "+dest); 
        if ~isfolder(dest),mkdir(dest);end
        writetable(S,fullfile(dest,id+"_features.csv"));
        hideTools(fig);
exportgraphics(fig,fullfile(dest,id+"_demo.png"),Resolution=160);
    otherwise
        error('Unknown mode. See README.');
end
end
function [x,g]=getPair(id)
x=imread("data/"+id+".png"); g=imread("data/"+id+"_segmentation.png")>0;
end
function reviewResults(U)
[i,ok]=listdlg('ListString',cellstr(U.ID),'SelectionMode','single','PromptString','Kết quả đã lưu');
if ~ok,return;end
id=U.ID(i); [x,g]=getPair(id); m=imread("experiment/results_local/"+id+".png")>0;
showCase(x,g,reshape(m,128,128,4),enhance(x),id+" / MATLAB R2025b");
end
function fig=showCase(x,g,M,v,id)
fig=figure('Color','w','Position',[40 100 1080 560]); tiledlayout(2,4,TileSpacing="compact");
nexttile; imshow(x); title("Ảnh RGB"); nexttile; imshow(v); title("Trung vị + CLAHE");
nexttile; if isempty(g),axis off;title("Không có nhãn");else, imshow(g);title("Mặt nạ chuẩn"); end
nexttile; imshow(x);hold on;contour(double(M(:,:,4)),[.5 .5],'c',LineWidth=1.5);
if ~isempty(g),contour(double(g),[.5 .5],'y',LineWidth=1);end
title("M4 xanh • Chuẩn vàng");
for k=1:4
    nexttile; m=M(:,:,k); imshow(m); label="M"+k;
    if ~isempty(g), label=label+sprintf(' | Dice %.3f',2*nnz(m&g)/(nnz(m)+nnz(g)));end
    title(label);
end
sgtitle(id,Interpreter='none');
end
function evaluateAll(U,A,B,dest)
if ~isfolder(dest),mkdir(dest);end
N=height(U); R=zeros(4*N,7); F=cell(N,1); sec=zeros(N,1);
for i=1:N
    [x,g]=getPair(U.ID(i)); timer=tic;
    [M,~,S]=lesionSegment(x,A,B);sec(i)=toc(timer); F{i}=S;
    imwrite(reshape(M,128,512),fullfile(dest,U.ID(i)+".png"));
    for k=1:4
        m=M(:,:,k); a=nnz(m&g); b=nnz(m); d=nnz(g);
        R(4*i-4+k,:)=[k 2*a/(b+d) a/(b+d-a) a/max(1,b) a/d b d];
    end
end
pairedStats(R,dest);
scores=array2table(R,VariableNames={'Method','Dice','IoU','Precision','Recall','Area','GT'});
scores.ID=repelem(U.ID,4); writetable(scores,fullfile(dest,'scores.csv'));
features=vertcat(F{:}); features.ID=U.ID; features.TotalSeconds=sec;
writetable(features,fullfile(dest,'features.csv'));
summary=groupsummary(scores,'Method','mean',{'Dice','IoU','Precision','Recall'});
disp(summary); writetable(summary,fullfile(dest,'summary.csv'));
fig=figure('Color','w'); bar(summary{:,3:6}); ylim([0 1]); xticklabels({'M1','M2','M3','M4'});
legend('Dice','IoU','Precision','Recall',Location='southoutside',Orientation='horizontal');
hideTools(fig);
exportgraphics(fig,fullfile(dest,'comparison.png'),Resolution=180);
end

function hideTools(fig)
for ax=reshape(findall(fig,'Type','axes'),1,[])
    if ~isempty(ax.Toolbar), ax.Toolbar.Visible='off'; end
end
drawnow;
end
