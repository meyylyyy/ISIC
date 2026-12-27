function pairedStats(R,dest)
D=reshape(R(:,2),4,[])'; pairs=[2 1;3 2;4 3;4 2];
rng(2026); n=size(D,1); idx=randi(n,n,10000); A=zeros(4,8);
for i=1:4
    p=pairs(i,:); d=D(:,p(1))-D(:,p(2)); boot=sort(mean(d(idx),1));
    ci=interp1(1:10000,boot,1+9999*[.025 .975]);
    A(i,:)=[p mean(d) ci nnz(d>0) nnz(d<0) nnz(d==0)];
end
writetable(array2table(A,VariableNames={'A','B','Diff','Low','High','Win','Loss','Tie'}),fullfile(dest,'paired.csv'));
end
