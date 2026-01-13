import type { TurboModule } from 'react-native';
import { TurboModuleRegistry } from 'react-native';

export interface Spec extends TurboModule {
  multiply(a: number, b: number): number;
  runModel(input: number[]): Promise<number[]>;
  runModelOnImage(fileUri: string): Promise<number[]>;
}

export default TurboModuleRegistry.getEnforcing<Spec>('HumanAuth');
