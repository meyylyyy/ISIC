function m=cleanMask(m)
se=strel('diamond',1);
m=imclose(imopen(logical(m),se),se);
if any(m,'all'), m=imfill(bwareafilt(m,1,8),4,'holes'); end
end
