function [M,v,S,p,q]=lesionSegment(x,A,B)
v=enhance(x);
% Use median per channel before grayscale for consistency with the benchmark.
z=x;
for j=1:3, z(:,:,j)=medfilt2(x(:,:,j),[3 3],'symmetric'); end
g=rgb2gray(z); M(:,:,1)=cleanMask(~imbinarize(g,graythresh(g)));
p=prob(A,x); q=prob(B,v);
M(:,:,2)=p>.5; M(:,:,3)=q>.5; M(:,:,4)=cleanMask(M(:,:,3));
m=M(:,:,4); area=nnz(m); perimeter=0; circ=NaN; rgb=nan(1,3);
if area>0
    R=regionprops(m,'Perimeter'); perimeter=R(1).Perimeter;
    if perimeter>0, circ=4*pi*area/perimeter^2; end
    a=reshape(x,[],3); rgb=mean(double(a(m(:),:)),1);
end
S=array2table([area,100*area/numel(m),perimeter,circ,rgb], ...
    VariableNames={'AreaPx','AreaPct','PerimeterPx','Circularity','R','G','B'});
end
function p=prob(N,x)
p=extractdata(predict(N,dlarray(single(x)/255,'SSCB')));
if isa(p,'gpuArray'), p=gather(p); end
p=reshape(p,128,128);
end
