package com.google.ar.core.examples.java.helloar;
import java.nio.ByteBuffer;

public final class YuvPixelsCheck {
  public static void main(String[] args) {
    ByteBuffer y=ByteBuffer.allocate(12), u=ByteBuffer.allocate(5), v=ByteBuffer.allocate(5);
    y.position(2);u.position(1);v.position(2);
    y.put(2,(byte)16);y.put(3,(byte)235);y.put(7,(byte)81);y.put(8,(byte)145);
    u.put(1,(byte)128);v.put(2,(byte)128);
    int[] pixels=YuvPixels.argb(2,2,new ByteBuffer[]{y,u,v},new int[]{5,3,3},new int[]{1,2,2});
    if(pixels[0]!=0xff000000 || pixels[1]!=0xffffffff) throw new AssertionError("Black/white or stride");
    if((pixels[2]&255)!=76 || (pixels[3]&255)!=150) throw new AssertionError("Limited range");
    u.put(1,(byte)90);v.put(2,(byte)240);
    pixels=YuvPixels.argb(2,2,new ByteBuffer[]{y,u,v},new int[]{5,3,3},new int[]{1,2,2});
    if(((pixels[2]>>16)&255)<250 || ((pixels[2]>>8)&255)>3 || (pixels[2]&255)>3) throw new AssertionError("Chroma order");
    int[] indices={1,2,3,4,5,6,7,8};
    if(YuvPixels.sample(indices,4,2,new float[]{2,0,1,0,2,0},0,0)!=2
        || YuvPixels.sample(indices,4,2,new float[]{2,0,1,0,2,0},.5f,.5f)!=7) throw new AssertionError("Crop mapping");
    try {YuvPixels.sample(indices,4,2,new float[]{1,0,-1,0,1,0},0,0);throw new AssertionError("Out of bounds accepted");}
    catch(IllegalArgumentException expected){}
    System.out.println("PASS YUV: offsets, padding, chroma stride/order, black/white/red, crop mapping");
  }
}
