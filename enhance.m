function out=enhance(x)
% CLAHE variant: 32x32 tiles, uniform redistribution, 50% blend.
b=zeros(128,128,3);
for k=1:3
    t=padarray(x(:,:,k),[1 1],'replicate');
    t=medfilt2(t,[3 3]); b(:,:,k)=double(t(2:end-1,2:end-1));
end
y=round(mean(b,3)); lut=zeros(4,4,256);
for i=1:4
    for j=1:4
        z=y((i-1)*32+(1:32),(j-1)*32+(1:32));
        h=min(12,accumarray(z(:)+1,1,[256 1]));
        lut(i,j,:)=255*cumsum(h+(1024-sum(h))/256)/1024;
    end
end
r=max(0,min(3,((0:127)+.5)/32-.5)); a=floor(r)+1; v=r-floor(r);
I=[a; min(a+1,4)]; F=[1-v;v]; u=zeros(128);
for i=1:2
    for j=1:2
        idx=I(i,:)' + 4*(I(j,:)-1) + 16*y;
        u=u+(F(i,:)'*F(j,:)).*lut(idx);
    end
end
out=uint8(b+.5*(u-y));
end
